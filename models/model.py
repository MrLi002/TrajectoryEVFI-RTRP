import torch
from torch import nn
from torch.nn import functional as F
from .blocks import conv3x3
from .synthesis import frame_encoder, event_encoder, Transformer
from .warp import backward_warp

from .endpoint_flow import EndpointFlow
from .trajectory import TrajectoryNet
from .flow_reverse import InverseFlow


def zero_conv3x3(in_channels, out_channels):
    conv = conv3x3(in_channels, out_channels)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


def blend_warped_frames(warp0, warp1, valid0, valid1, weight0):
    """Mix two valid sources, copy a lone valid source, or use a zero base."""
    valid0, valid1 = valid0.bool(), valid1.bool()
    mixed = weight0 * warp0 + (1 - weight0) * warp1
    return torch.where(
        valid0 & valid1, mixed, torch.where(valid0, warp0, torch.where(valid1, warp1, 0.0))
    )


class MyModel(nn.Module):
    def __init__(self, voxel_bins=16, motion_bins=8, steps=16, temperature=0.07):
        super().__init__()
        if min(steps, motion_bins, voxel_bins) < 2 or temperature <= 0:
            raise ValueError("steps and bin counts must be >=2; temperature must be positive")
        self.steps, self.motion_bins, self.voxel_bins = steps, motion_bins, voxel_bins
        self.scale = 3
        self.stage = "joint"
        unit_dim = 44
        self.endpoint = EndpointFlow(temperature)
        self.motion = TrajectoryNet(motion_bins)
        self.inverse = InverseFlow(voxel_bins)
        self.encoder_f = frame_encoder(3, unit_dim // 4)
        self.encoder_e = event_encoder(voxel_bins, unit_dim // 2)
        self.transformer = Transformer(unit_dim * 2)
        self.heads = nn.ModuleList(
            [zero_conv3x3(c, 4) for c in (unit_dim * 2, unit_dim * 4, unit_dim * 8)]
        )

    def encode_pair(self, a, b):
        encoded = self.encoder_f(torch.cat([a, b], 0))
        return tuple(zip(*(x.chunk(2, 0) for x in encoded)))

    def bwarp(self, x, flo, *, return_mask=False, source_validity=None):
        return backward_warp(
            x,
            flo,
            align_corners=True,
            threshold=0.999,
            return_mask=return_mask,
            source_validity=source_validity,
        )

    def Img_pyramid(self, Img):
        img_pyr = []
        img_pyr.append(Img)
        for i in range(1, 3):
            img_pyr.append(F.interpolate(Img, scale_factor=0.5**i, mode="bilinear"))
        return img_pyr

    def synthesis(self, batch, flow_out):
        # 对初始图片进行编码，获得多尺度图片特征
        if "_frame_features" in batch:
            f_frame0, f_frame1 = batch["_frame_features"]
        else:
            f_frame0, f_frame1 = self.encode_pair(batch["image_input0"], batch["image_input1"])
        OF_t0_pyramid = flow_out["flow_t0_dict"]
        OF_t1_pyramid = flow_out["flow_t1_dict"]
        # 获得多尺度图片
        I0_pyramid = self.Img_pyramid(batch["image_input0"])
        I1_pyramid = self.Img_pyramid(batch["image_input1"])
        # 获得多尺度事件特征
        pair = self.encoder_e(torch.cat([batch["event_input_0t"], batch["event_input_t1"]], 0))
        f_event_0t, f_event_t1 = zip(*(v.chunk(2, 0) for v in pair))
        source_validity = batch.get("source_validity")
        validity_pyramid = (
            self.Img_pyramid(source_validity) if source_validity is not None else [None] * self.scale
        )
        # 计算事件密度
        density0 = batch["event_input_0t"].abs().sum(1, keepdim=True).log1p()
        density1 = batch["event_input_t1"].abs().sum(1, keepdim=True).log1p()
        warped_feature, frame_feature, event_feature, warps, hints = [], [], [], [], []
        for idx in range(self.scale):
            validity = validity_pyramid[idx]
            paired = torch.cat(
                (
                    torch.cat((f_frame0[idx], I0_pyramid[idx]), 1),
                    torch.cat((f_frame1[idx], I1_pyramid[idx]), 1),
                ),
                0,
            )
            warped, valid = self.bwarp(
                paired,
                torch.cat((OF_t0_pyramid[idx], OF_t1_pyramid[idx]), 0),
                return_mask=True,
                source_validity=None if validity is None else validity.repeat(2, 1, 1, 1),
            )
            frame0_warped, frame1_warped = warped.chunk(2, 0)
            valid0, valid1 = valid.chunk(2, 0)
            warped_feature.append(torch.cat((frame0_warped, frame1_warped), dim=1))
            frame_feature.append(torch.cat((f_frame0[idx], f_frame1[idx]), dim=1))
            event_feature.append(torch.cat((f_event_0t[idx], f_event_t1[idx]), dim=1))
            w0, w1 = frame0_warped[:, -3:], frame1_warped[:, -3:]  # 最后 3 个通道是变形后的 RGB
            warps.append((w0, w1, valid0, valid1))
            disagreement = (w0 - w1).abs().mean(1, keepdim=True) * valid0 * valid1
            hints.append(
                torch.cat(
                    [
                        valid0,
                        valid1,
                        disagreement,
                        F.adaptive_avg_pool2d(density0, w0.shape[-2:]),
                        F.adaptive_avg_pool2d(density1, w0.shape[-2:]),
                        flow_out["aux"][idx],
                    ],
                    1,
                )
            )
        features = self.transformer(event_feature, frame_feature, warped_feature, hints)
        outputs, masks, residuals = [], [], []
        for head, feature, (w0, w1, valid0, valid1) in zip(self.heads, features, warps):
            out = head(feature)
            m = torch.sigmoid(out[:, :1].float())
            base = blend_warped_frames(w0, w1, valid0, valid1, m)
            # 在底图上加残差 R，用来修正混合补不好的地方，比如亮度变化、遮挡区域、边缘细节。
            residual = out[:, 1:]
            outputs.append(base + residual)
            masks.append(m.detach())
            residuals.append(residual.detach())
        return outputs, {"mask": masks, "residual": residuals}

    def set_stage(self, stage):
        if stage not in ("endpoint", "trajectory", "selfsup", "synthesis", "joint"):
            raise ValueError(stage)
        self.stage = stage
        for name, param in self.named_parameters():
            part = name.split(".")[0]
            group = (
                "endpoint"
                if part == "endpoint"
                else "trajectory" if part in ("motion", "inverse") else "synthesis"
            )
            param.requires_grad_(
                stage == "joint" or stage == group or (stage == "selfsup" and group == "trajectory")
            )

    def estimate_trajectory(self, batch):
        # 获取两帧RGB图像
        x, y = batch["image_input0"], batch["image_input1"]
        if (
            x.shape != y.shape
            or x.shape[1] != 3
            or min(x.shape[-2:]) < 16
            or any(d % 8 for d in x.shape[-2:])
        ):
            raise ValueError("Need equal RGB images with H,W >=16 and divisible by 8")
        supervise = self.training and self.stage in ("endpoint", "joint")
        # 估计双向端点光流
        match = self.endpoint(x, y, batch.get("source_validity"), return_matches=supervise)
        endpoints = match[0] if supervise else match
        state = {"endpoints": endpoints}
        if supervise:
            state["before_propagation"] = match[1]

        # 第二阶段
        if self.stage != "endpoint":
            # 获取完整事件流
            e = batch["event_motion"]
            if e.shape != (x.shape[0], self.steps, self.motion_bins, *x.shape[-2:]):
                raise ValueError(f"Invalid event_motion shape: {e.shape}")
            # 利用事件修正线性轨迹
            state["tracks"] = self.motion(endpoints, e, batch.get("source_validity"))
        return state

    def render_at_time(self, batch, state):
        out = self.inverse(state["endpoints"], state["tracks"], batch)
        result = dict(state, flow_out=out)
        if self.stage in ("joint", "synthesis"):
            result["interp_out"], result["synth_details"] = self.synthesis(batch, out)
        return result

    def forward(self, batch):
        state = self.estimate_trajectory(batch)
        return state if self.stage == "endpoint" else self.render_at_time(batch, state)
