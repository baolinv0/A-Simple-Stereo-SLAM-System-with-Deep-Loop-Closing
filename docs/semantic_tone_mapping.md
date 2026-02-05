# Semantic Adjustable Tone Mapping

This module provides a semantic-adjustable tone mapping pipeline designed for
16-bit linear input, segmentation maps, exposure EV, and optional GT supervision.
It targets mobile ISP integration where per-class brightness control is needed.

## Key ideas

- **16-bit linear input** is converted to float and exposure compensated.
- A **base tone mapping curve** (Reinhard or Filmic) is applied.
- **Per-class gains** are computed using GT supervision (least squares) or
  user-defined targets.
- **Per-class strength** blends between base and adjusted output to support
  product tuning.

## API

Header: `include/myslam/tonemapping.h`

```
myslam::SemanticToneMappingResult ApplySemanticToneMapping(
    const cv::Mat& linear16,
    const cv::Mat& segmap,
    float exposure_ev,
    const myslam::SemanticToneMappingConfig& config,
    const cv::Mat& gt = cv::Mat());
```

Supported formats:
- `linear16`: `CV_16UC1` or `CV_16UC3`
- `segmap`: `CV_8UC1` or `CV_16UC1` (labels)
- `gt` (optional): `CV_8U`, `CV_16U`, or `CV_32F`, 1 or 3 channels

## Example usage

```
myslam::SemanticToneMappingConfig cfg;
cfg.num_classes = 19;
cfg.curve = myslam::ToneMapCurve::kFilmic;
cfg.semantic_strength = std::vector<float>(cfg.num_classes, 1.0f);
cfg.semantic_gains = std::vector<float>(cfg.num_classes, 1.0f);
cfg.target_luma = std::vector<float>(cfg.num_classes, 0.45f);
cfg.output_16bit = false;

auto result = myslam::ApplySemanticToneMapping(
    linear16, segmap, exposure_ev, cfg, gt);

cv::Mat output = result.output;
std::vector<float> gains = result.stats.class_gain;
```

## GT supervision behavior

If `gt` is provided, the module computes a per-class gain that minimizes
the mean squared error between base tone-mapped luminance and GT luminance:

```
gain = sum(base * gt) / (sum(base * base) + regularization)
```

The gain is then clamped to `[min_gain, max_gain]` and multiplied by any
`semantic_gains` provided in the config for manual tuning.

