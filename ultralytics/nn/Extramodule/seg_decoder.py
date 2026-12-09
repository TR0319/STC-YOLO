import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallObjectEnhancedDecoder(nn.Module):
    """针对遥感小目标石堆墓检测的增强解耦头，适配YOLOv8"""

    def __init__(self, nc=1, ch=(), scales=3, feature_channels=256):
        super().__init__()
        # 确保 scales 是整数
        if isinstance(scales, list):
            scales = scales[0]  # 如果传入的是列表，取第一个元素

        # 确保其他参数也是正确的类型
        if isinstance(nc, list):
            nc = nc[0]
        if isinstance(feature_channels, list):
            feature_channels = feature_channels[0]

        self.nc = nc  # 类别数
        # 正确解析通道输入
        self.nl = len(ch) if isinstance(ch, (list, tuple)) else 1
        self.channels = [ch] if isinstance(ch, int) else ch
        self.scales = scales
        self.reg_max = 16
        self.feature_channels = feature_channels

        # 添加 stride 属性 - 这是关键修复
        self.stride = None  # 初始化为 None，会在模型构建后设置

        # 添加 f 属性表示输入层索引
        # 对于三尺度输入，使用 [-1, -2, -3] 或 [17, 20, 23]
        self.f = [-1, -2, -3]  # 假设使用最后三个特征层

        # 小目标增强模块 - 使用 self.channels
        self.small_object_attention = nn.ModuleList([
            SmallObjectAttention(self.channels[i]) for i in range(self.nl)
        ])

        # 多尺度特征融合 - 使用 self.channels
        self.feature_fusion = FeatureFusionNetwork(self.channels, feature_channels)

        # 增强的回归分支
        self.reg_convs = nn.ModuleList()
        self.box_preds = nn.ModuleList()

        # 增强的分类分支
        self.cls_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()

        # 中心点预测分支（帮助定位小目标）
        self.centerness_convs = nn.ModuleList()
        self.centerness_preds = nn.ModuleList()

        # 添加类型检查
        assert isinstance(self.scales, int), f"scales must be integer, got {type(self.scales)}"
        assert isinstance(self.nc, int), f"nc must be integer, got {type(self.nc)}"
        assert isinstance(self.feature_channels,
                          int), f"feature_channels must be integer, got {type(self.feature_channels)}"

        for i in range(self.scales):
            # 回归分支
            self.reg_convs.append(nn.Sequential(
                DepthwiseSeparableConv(feature_channels, feature_channels, 3, 1),
                nn.GELU(),
                DepthwiseSeparableConv(feature_channels, feature_channels, 3, 1),
                nn.GELU(),
            ))
            self.box_preds.append(nn.Conv2d(feature_channels, 4 * self.reg_max, 1))

            # 分类分支
            self.cls_convs.append(nn.Sequential(
                DepthwiseSeparableConv(feature_channels, feature_channels, 3, 1),
                nn.GELU(),
                DepthwiseSeparableConv(feature_channels, feature_channels, 3, 1),
                nn.GELU(),
            ))
            self.cls_preds.append(nn.Conv2d(feature_channels, nc, 1))

            # 中心点预测分支
            self.centerness_convs.append(nn.Sequential(
                DepthwiseSeparableConv(feature_channels, feature_channels, 3, 1),
                nn.GELU(),
            ))
            self.centerness_preds.append(nn.Conv2d(feature_channels, 1, 1))

        # 初始化权重
        self.initialize_biases()

    def initialize_biases(self):
        # 初始化偏置以提高小目标检测性能
        for a, b, c in zip(self.box_preds, self.cls_preds, self.centerness_preds):
            a.bias.data[:] = 1.0
            b.bias.data[:] = -4.5
            c.bias.data[:] = -2.0  # 中心点预测初始偏向抑制

    def forward(self, x):
        # 确保输入是列表形式
        if not isinstance(x, list):
            x = [x]

        # 验证输入层数量
        assert len(x) == self.nl, \
            f"输入层数量({len(x)})与预期({self.nl})不匹配"

        # 小目标增强
        enhanced_features = [self.small_object_attention[i](x[i]) for i in range(self.nl)]

        # 多尺度融合
        fused_features = self.feature_fusion(enhanced_features)

        # 预测输出
        box_outputs = []
        cls_outputs = []
        centerness_outputs = []

        for i in range(self.scales):
            # 回归预测
            reg_x = self.reg_convs[i](fused_features[i])
            box_outputs.append(self.box_preds[i](reg_x))

            # 分类预测
            cls_x = self.cls_convs[i](fused_features[i])
            cls_outputs.append(self.cls_preds[i](cls_x))

            # 中心点预测
            centerness_x = self.centerness_convs[i](fused_features[i])
            centerness_outputs.append(self.centerness_preds[i](centerness_x))

        # 适配YOLOv8输出格式
        return self._format_yolov8_output(box_outputs, cls_outputs, centerness_outputs)

    def _format_yolov8_output(self, box_outputs, cls_outputs, centerness_outputs):
        """将模型输出格式转换为YOLOv8期望的格式"""
        outputs = []
        for box, cls, center in zip(box_outputs, cls_outputs, centerness_outputs):
            # 组合边界框、分类和中心点预测
            # YOLOv8使用的格式：[batch, anchors, 4+1+nc]
            # 其中4是边界框参数，1是目标置信度，nc是类别数
            # 这里我们将中心点预测作为目标置信度的一部分
            batch_size, _, height, width = box.shape
            box = box.view(batch_size, 4, self.reg_max, height, width).permute(0, 1, 3, 4, 2).contiguous()
            box = box.view(batch_size, 4 * height * width, self.reg_max)

            cls = cls.permute(0, 2, 3, 1).contiguous().view(batch_size, cls.size(1), height * width).permute(0, 2, 1)
            center = center.permute(0, 2, 3, 1).contiguous().view(batch_size, -1, 1)

            # 组合输出
            output = torch.cat([box, center, cls], dim=2)
            outputs.append(output)

        return outputs


# 以下辅助类保持功能不变，仅优化参数兼容性
class SmallObjectAttention(nn.Module):
    """小目标注意力模块：增强小目标特征的通道和空间响应"""

    def __init__(self, in_channels):
        super().__init__()
        self.channel_attn = ChannelAttention(in_channels)
        self.spatial_attn = SpatialAttention(in_channels)

    def forward(self, x):
        return x * self.channel_attn(x) * self.spatial_attn(x)  # 联合注意力


class ChannelAttention(nn.Module):
    """通道注意力：突出重要特征通道"""

    def __init__(self, in_channels, reduction_ratio=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, 1, bias=False)
        )

    def forward(self, x):
        return torch.sigmoid(self.fc(x) + self.fc(torch.max(x, dim=2, keepdim=True)[0]))  # 融合平均/最大池化


class SpatialAttention(nn.Module):
    """空间注意力：突出小目标所在区域"""

    def __init__(self, in_channels, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg_pool = torch.mean(x, dim=1, keepdim=True)  # 平均池化
        max_pool = torch.max(x, dim=1, keepdim=True)[0]  # 最大池化
        return torch.sigmoid(self.conv(torch.cat([avg_pool, max_pool], dim=1)))


class FeatureFusionNetwork(nn.Module):
    """多尺度特征融合：优化小目标特征传递"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels if isinstance(in_channels, list) else [in_channels]
        self.num_levels = len(self.in_channels)
        self.out_channels = out_channels

        # 特征通道适配（统一到out_channels）
        self.adapt_convs = nn.ModuleList([
            nn.Conv2d(c, out_channels, 1) for c in self.in_channels
        ])

        # 自上而下融合（高分辨率→低分辨率，传递细节特征）
        self.top_down = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.GELU()
            ) for _ in range(self.num_levels - 1)
        ])

        # 自下而上融合（低分辨率→高分辨率，传递语义特征）
        self.bottom_up = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1),  # 下采样
                nn.GELU()
            ) for _ in range(self.num_levels - 1)
        ])

        # 输出特征调整
        self.output_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.GELU()
            ) for _ in range(self.num_levels)
        ])

    def forward(self, features):
        """融合多尺度特征：输入[高分辨率, 中分辨率, 低分辨率]"""
        assert len(features) == self.num_levels, f"输入特征数量({len(features)})与层级数量({self.num_levels})不匹配"

        # 通道适配
        features = [self.adapt_convs[i](feat) for i, feat in enumerate(features)]

        # 自上而下融合（从最高层级开始）
        top_down_feats = [features[-1]]  # 初始化为最低分辨率特征
        for i in range(self.num_levels - 2, -1, -1):
            # 上采样并与当前层级融合
            upsampled = F.interpolate(top_down_feats[-1], size=features[i].shape[2:], mode='nearest')
            fused = features[i] + upsampled
            top_down_feats.append(self.top_down[i](fused))
        top_down_feats = top_down_feats[::-1]  # 反转顺序：[高分辨率, 中分辨率, 低分辨率]

        # 自下而上融合（补充语义信息）
        bottom_up_feats = [top_down_feats[0]]  # 初始化为最高分辨率特征
        for i in range(self.num_levels - 1):
            # 下采样并与当前层级融合
            downsampled = self.bottom_up[i](bottom_up_feats[-1])
            fused = top_down_feats[i + 1] + downsampled
            bottom_up_feats.append(self.output_convs[i + 1](fused))

        return bottom_up_feats


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积：减少参数量，增强小目标特征提取"""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size, stride, padding,
            groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)  # 新增BN层，增强稳定性

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return self.bn(x)

def integrate_custom_decoder(original_model, nc=1, feature_channels=256):
    """将自定义解码器集成到YOLOv8模型"""
    # 获取原始检测头的关键参数
    original_head = original_model.model[-1]
    feature_indices = original_head.f  # 特征层索引（如[17, 20, 23]）
    in_channels = [original_model.model[f].conv.out_channels for f in feature_indices]  # 输入通道

    # 创建自定义解码器（传入原始特征索引，避免越界）
    custom_head = SmallObjectEnhancedDecoder(
        nc=nc,
        ch=in_channels,
        f=feature_indices,  # 关键：复用原始索引
        feature_channels=feature_channels
    )

    # 复制步长信息（YOLOv8计算坐标需要）
    custom_head.stride = original_head.stride
    original_model.model[-1] = custom_head  # 替换检测头
    return original_model




# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
#
# class SmallObjectEnhancedDecoder(nn.Module):
#     """针对遥感小目标石堆墓检测的增强解耦头，适配YOLOv8"""
#
#     def __init__(self, nc=1, ch=(), scales=3, feature_channels=256):
#         super().__init__()
#         # 确保 scales 是整数
#         if isinstance(scales, list):
#             scales = scales[0]  # 如果传入的是列表，取第一个元素
#
#         # 确保其他参数也是正确的类型
#         if isinstance(nc, list):
#             nc = nc[0]
#         if isinstance(feature_channels, list):
#             feature_channels = feature_channels[0]
#
#         self.nc = nc  # 类别数
#         # 正确解析通道输入
#         self.nl = len(ch) if isinstance(ch, (list, tuple)) else 1
#         self.channels = [ch] if isinstance(ch, int) else ch
#         self.scales = scales
#         self.reg_max = 16
#         self.feature_channels = feature_channels
#
#         # 添加 stride 属性 - 这是关键修复
#         self.stride = None  # 初始化为 None，会在模型构建后设置
#
#         # 添加 f 属性表示输入层索引
#         # 对于三尺度输入，使用 [-1, -2, -3] 或 [17, 20, 23]
#         self.f = [-1, -2, -3]  # 假设使用最后三个特征层
#
#         # 小目标增强模块 - 使用 self.channels
#         self.small_object_attention = nn.ModuleList([
#             SmallObjectAttention(self.channels[i]) for i in range(self.nl)
#         ])
#
#         # 多尺度特征融合 - 使用 self.channels
#         self.feature_fusion = FeatureFusionNetwork(self.channels, feature_channels)
#
#         # 增强的回归分支
#         self.reg_convs = nn.ModuleList()
#         self.box_preds = nn.ModuleList()
#
#         # 增强的分类分支
#         self.cls_convs = nn.ModuleList()
#         self.cls_preds = nn.ModuleList()
#
#         # 中心点预测分支（帮助定位小目标）
#         self.centerness_convs = nn.ModuleList()
#         self.centerness_preds = nn.ModuleList()
#
#         # 添加类型检查
#         assert isinstance(self.scales, int), f"scales must be integer, got {type(self.scales)}"
#         assert isinstance(self.nc, int), f"nc must be integer, got {type(self.nc)}"
#         assert isinstance(self.feature_channels,
#                           int), f"feature_channels must be integer, got {type(self.feature_channels)}"
#
#         for i in range(self.scales):
#             # 回归分支
#             self.reg_convs.append(nn.Sequential(
#                 DepthwiseSeparableConv(feature_channels, feature_channels, 3, 1),
#                 nn.GELU(),
#                 DepthwiseSeparableConv(feature_channels, feature_channels, 3, 1),
#                 nn.GELU(),
#             ))
#             self.box_preds.append(nn.Conv2d(feature_channels, 4 * self.reg_max, 1))
#
#             # 分类分支
#             self.cls_convs.append(nn.Sequential(
#                 DepthwiseSeparableConv(feature_channels, feature_channels, 3, 1),
#                 nn.GELU(),
#                 DepthwiseSeparableConv(feature_channels, feature_channels, 3, 1),
#                 nn.GELU(),
#             ))
#             self.cls_preds.append(nn.Conv2d(feature_channels, nc, 1))
#
#             # 中心点预测分支
#             self.centerness_convs.append(nn.Sequential(
#                 DepthwiseSeparableConv(feature_channels, feature_channels, 3, 1),
#                 nn.GELU(),
#             ))
#             self.centerness_preds.append(nn.Conv2d(feature_channels, 1, 1))
#
#         # 初始化权重
#         self.initialize_biases()
#
#     def initialize_biases(self):
#         # 初始化偏置以提高小目标检测性能
#         for a, b, c in zip(self.box_preds, self.cls_preds, self.centerness_preds):
#             a.bias.data[:] = 1.0
#             b.bias.data[:] = -4.5
#             c.bias.data[:] = -2.0  # 中心点预测初始偏向抑制
#
#     def forward(self, x):
#         # 确保输入是列表形式
#         if not isinstance(x, list):
#             x = [x]
#
#         # 验证输入层数量
#         assert len(x) == self.nl, \
#             f"输入层数量({len(x)})与预期({self.nl})不匹配"
#
#         # 小目标增强
#         enhanced_features = [self.small_object_attention[i](x[i]) for i in range(self.nl)]
#
#         # 多尺度融合
#         fused_features = self.feature_fusion(enhanced_features)
#
#         # 预测输出
#         box_outputs = []
#         cls_outputs = []
#         centerness_outputs = []
#
#         for i in range(self.scales):
#             # 回归预测
#             reg_x = self.reg_convs[i](fused_features[i])
#             box_outputs.append(self.box_preds[i](reg_x))
#
#             # 分类预测
#             cls_x = self.cls_convs[i](fused_features[i])
#             cls_outputs.append(self.cls_preds[i](cls_x))
#
#             # 中心点预测
#             centerness_x = self.centerness_convs[i](fused_features[i])
#             centerness_outputs.append(self.centerness_preds[i](centerness_x))
#
#         # 适配YOLOv8输出格式
#         return self._format_yolov8_output(box_outputs, cls_outputs, centerness_outputs)
#
#     def _format_yolov8_output(self, box_outputs, cls_outputs, centerness_outputs):
#         """将模型输出格式转换为YOLOv8期望的格式"""
#         outputs = []
#         for box, cls, center in zip(box_outputs, cls_outputs, centerness_outputs):
#             # 组合边界框、分类和中心点预测
#             # YOLOv8使用的格式：[batch, anchors, 4+1+nc]
#             # 其中4是边界框参数，1是目标置信度，nc是类别数
#             # 这里我们将中心点预测作为目标置信度的一部分
#             batch_size, _, height, width = box.shape
#             box = box.view(batch_size, 4, self.reg_max, height, width).permute(0, 1, 3, 4, 2).contiguous()
#             box = box.view(batch_size, 4 * height * width, self.reg_max)
#
#             cls = cls.permute(0, 2, 3, 1).contiguous().view(batch_size, cls.size(1), height * width).permute(0, 2, 1)
#             center = center.permute(0, 2, 3, 1).contiguous().view(batch_size, -1, 1)
#
#             # 组合输出
#             output = torch.cat([box, center, cls], dim=2)
#             outputs.append(output)
#
#         return outputs
#
# # class SmallObjectEnhancedDecoder(nn.Module):
# #     """针对遥感小目标石堆墓检测的增强解耦头"""
# #
# #     def __init__(self, nc=1, ch=(), scales=3, feature_channels=256):
# #         super().__init__()
# #         # 确保 scales 是整数
# #         if isinstance(scales, list):
# #             scales = scales[0]  # 如果传入的是列表，取第一个元素
# #
# #         # 确保其他参数也是正确的类型
# #         if isinstance(nc, list):
# #             nc = nc[0]
# #         if isinstance(feature_channels, list):
# #             feature_channels = feature_channels[0]
# #
# #         self.nc = nc
# #         # 正确解析通道输入
# #         self.nl = len(ch) if isinstance(ch, (list, tuple)) else 1
# #         self.channels = [ch] if isinstance(ch, int) else ch
# #         self.scales = scales
# #         self.reg_max = 16
# #         self.feature_channels = feature_channels
# #
# #         # 添加 stride 属性 - 这是关键修复
# #         self.stride = None  # 初始化为 None，会在模型构建后设置
# #
# #         # 添加 f 属性表示输入层索引
# #         # 对于三尺度输入，使用 [-1, -2, -3] 或 [17, 20, 23]
# #         self.f = [-1, -2, -3]  # 假设使用最后三个特征层
# #
# #         # 小目标增强模块 - 使用 self.channels
# #         self.small_object_attention = nn.ModuleList([
# #             SmallObjectAttention(self.channels[i]) for i in range(self.nl)
# #         ])
# #
# #         # 多尺度特征融合 - 使用 self.channels
# #         self.feature_fusion = FeatureFusionNetwork(self.channels, feature_channels)
# #
# #         # 增强的回归分支
# #         self.reg_convs = nn.ModuleList()
# #         self.box_preds = nn.ModuleList()
# #
# #         # 增强的分类分支
# #         self.cls_convs = nn.ModuleList()
# #         self.cls_preds = nn.ModuleList()
# #
# #         # 中心点预测分支（帮助定位小目标）
# #         self.centerness_convs = nn.ModuleList()
# #         self.centerness_preds = nn.ModuleList()
# #
# #         # 添加类型检查
# #         assert isinstance(self.scales, int), f"scales must be integer, got {type(self.scales)}"
# #         assert isinstance(self.nc, int), f"nc must be integer, got {type(self.nc)}"
# #         assert isinstance(self.feature_channels,
# #                           int), f"feature_channels must be integer, got {type(self.feature_channels)}"
# #
# #         for i in range(self.scales):
# #             # 回归分支
# #             self.reg_convs.append(nn.Sequential(
# #                 DepthwiseSeparableConv(feature_channels, feature_channels, 3, 1),
# #                 nn.GELU(),
# #                 DepthwiseSeparableConv(feature_channels, feature_channels, 3, 1),
# #                 nn.GELU(),
# #             ))
# #             self.box_preds.append(nn.Conv2d(feature_channels, 4 * self.reg_max, 1))
# #
# #             # 分类分支
# #             self.cls_convs.append(nn.Sequential(
# #                 DepthwiseSeparableConv(feature_channels, feature_channels, 3, 1),
# #                 nn.GELU(),
# #                 DepthwiseSeparableConv(feature_channels, feature_channels, 3, 1),
# #                 nn.GELU(),
# #             ))
# #             self.cls_preds.append(nn.Conv2d(feature_channels, nc, 1))
# #
# #             # 中心点预测分支
# #             self.centerness_convs.append(nn.Sequential(
# #                 DepthwiseSeparableConv(feature_channels, feature_channels, 3, 1),
# #                 nn.GELU(),
# #             ))
# #             self.centerness_preds.append(nn.Conv2d(feature_channels, 1, 1))
# #
# #         # 初始化权重
# #         self.initialize_biases()
# #
# #     def initialize_biases(self):
# #         # 初始化偏置以提高小目标检测性能
# #         for a, b, c in zip(self.box_preds, self.cls_preds, self.centerness_preds):
# #             a.bias.data[:] = 1.0
# #             b.bias.data[:] = -4.5
# #             c.bias.data[:] = -2.0  # 中心点预测初始偏向抑制
# #
# #     def forward(self, x):
# #         # 确保输入是列表形式
# #         if not isinstance(x, list):
# #             x = [x]
# #
# #         # 验证输入层数量
# #         assert len(x) == self.nl, \
# #             f"输入层数量({len(x)})与预期({self.nl})不匹配"
# #
# #         # 小目标增强
# #         enhanced_features = [self.small_object_attention[i](x[i]) for i in range(self.nl)]
# #
# #         # 多尺度融合
# #         fused_features = self.feature_fusion(enhanced_features)
# #
# #         # 预测输出
# #         box_outputs = []
# #         cls_outputs = []
# #         centerness_outputs = []
# #
# #         for i in range(self.scales):
# #             # 回归预测
# #             reg_x = self.reg_convs[i](fused_features[i])
# #             box_outputs.append(self.box_preds[i](reg_x))
# #
# #             # 分类预测
# #             cls_x = self.cls_convs[i](fused_features[i])
# #             cls_outputs.append(self.cls_preds[i](cls_x))
# #
# #             # 中心点预测
# #             centerness_x = self.centerness_convs[i](fused_features[i])
# #             centerness_outputs.append(self.centerness_preds[i](centerness_x))
# #
# #         return box_outputs, cls_outputs, centerness_outputs
#
#
# class SmallObjectAttention(nn.Module):
#     """小目标注意力模块，增强小目标特征"""
#
#     def __init__(self, in_channels):
#         super().__init__()
#         self.spatial_attn = SpatialAttention(in_channels)
#         self.channel_attn = ChannelAttention(in_channels)
#
#     def forward(self, x):
#         # 空间注意力和通道注意力结合
#         spatial_out = self.spatial_attn(x)
#         channel_out = self.channel_attn(x)
#         return x * spatial_out * channel_out
#
#
# class ChannelAttention(nn.Module):
#     """通道注意力机制"""
#
#     def __init__(self, in_channels, reduction_ratio=16):
#         super().__init__()
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#         self.max_pool = nn.AdaptiveMaxPool2d(1)
#
#         self.fc = nn.Sequential(
#             nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False),
#             nn.ReLU(),
#             nn.Conv2d(in_channels // reduction_ratio, in_channels, 1, bias=False),
#         )
#
#     def forward(self, x):
#         avg_out = self.fc(self.avg_pool(x))
#         max_out = self.fc(self.max_pool(x))
#         out = avg_out + max_out
#         return torch.sigmoid(out)
#
#
# class SpatialAttention(nn.Module):
#     """空间注意力机制"""
#
#     def __init__(self, in_channels, kernel_size=7):
#         super().__init__()
#         self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
#
#     def forward(self, x):
#         avg_out = torch.mean(x, dim=1, keepdim=True)
#         max_out, _ = torch.max(x, dim=1, keepdim=True)
#         out = torch.cat([avg_out, max_out], dim=1)
#         out = self.conv(out)
#         return torch.sigmoid(out)
#
#
# class FeatureFusionNetwork(nn.Module):
#     """多尺度特征融合网络，特别优化小目标特征提取"""
#     def __init__(self, in_channels, out_channels):
#         super().__init__()
#         # 确保输入通道是列表形式
#         if isinstance(in_channels, int):
#             in_channels = [in_channels]
#         self.num_levels = len(in_channels)
#
#         # 特征调整卷积
#         self.adapt_convs = nn.ModuleList([
#             nn.Conv2d(in_channels[i], out_channels, 1) for i in range(self.num_levels)
#         ])
#
#         # 自上而下路径（用于融合高分辨率特征）
#         self.top_down_path = nn.ModuleList()
#         for i in range(self.num_levels - 1):
#             self.top_down_path.append(nn.Sequential(
#                 nn.Conv2d(out_channels, out_channels, 3, padding=1),
#                 nn.GELU()
#             ))
#
#         # 自下而上路径（用于融合上下文信息）
#         self.bottom_up_path = nn.ModuleList()
#         for i in range(self.num_levels - 1):
#             self.bottom_up_path.append(nn.Sequential(
#                 nn.Conv2d(out_channels, out_channels, 3, padding=1, stride=2),
#                 nn.GELU()
#             ))
#
#         # 输出调整
#         self.output_convs = nn.ModuleList([
#             nn.Sequential(
#                 nn.Conv2d(out_channels, out_channels, 3, padding=1),
#                 nn.GELU()
#             ) for _ in range(self.num_levels)
#         ])
#
#     def forward(self, features):
#         # 调整特征维度
#         features = [self.adapt_convs[i](features[i]) for i in range(self.num_levels)]
#
#         # 自上而下融合
#         td_features = [features[-1]]
#         for i in range(self.num_levels - 2, -1, -1):
#             upsampled = F.interpolate(td_features[-1], scale_factor=2, mode='nearest')
#             merged = features[i] + upsampled
#             td_features.append(self.top_down_path[i](merged))
#         td_features = td_features[::-1]
#
#         # 自下而上融合
#         bu_features = [td_features[0]]
#         for i in range(self.num_levels - 1):
#             downsampled = self.bottom_up_path[i](bu_features[-1])
#             merged = td_features[i + 1] + downsampled
#             bu_features.append(self.output_convs[i + 1](merged))
#
#         return bu_features
#
#
# class DepthwiseSeparableConv(nn.Module):
#     """深度可分离卷积，减少参数量同时保持性能"""
#
#     def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
#         super().__init__()
#         self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size,
#                                    stride, padding, groups=in_channels, bias=False)
#         self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False)
#
#     def forward(self, x):
#         x = self.depthwise(x)
#         x = self.pointwise(x)
#         return x
#
