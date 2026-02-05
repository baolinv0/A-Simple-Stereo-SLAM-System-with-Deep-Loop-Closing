#ifndef MYSLAM_TONEMAPPING_H
#define MYSLAM_TONEMAPPING_H

#include "myslam/common_include.h"

namespace myslam{

enum class ToneMapCurve {
    kReinhard = 0,
    kFilmic = 1
};

struct SemanticToneMappingConfig {
    int num_classes = 256;
    ToneMapCurve curve = ToneMapCurve::kReinhard;
    float linear_max = 65535.0f;
    float max_hdr = 8.0f;
    float exposure_ev_min = -10.0f;
    float exposure_ev_max = 10.0f;
    float gamma = 2.2f;
    bool apply_gamma = true;
    bool output_16bit = false;
    float min_gain = 0.5f;
    float max_gain = 2.0f;
    float gain_regularization = 1e-4f;
    float white_point = 11.2f;

    // Optional per-class settings, each must match num_classes.
    std::vector<float> semantic_gains;
    std::vector<float> semantic_strength;
    std::vector<float> target_luma;
};

struct SemanticToneMappingStats {
    float exposure_scale = 1.0f;
    std::vector<int> class_counts;
    std::vector<float> class_mean_base_luma;
    std::vector<float> class_mean_gt_luma;
    std::vector<float> class_gain;
};

struct SemanticToneMappingResult {
    cv::Mat output;
    SemanticToneMappingStats stats;
};

// Apply semantic adjustable tone mapping.
// Input: 16-bit linear data + segmentation map + exposure EV + optional GT.
SemanticToneMappingResult ApplySemanticToneMapping(
    const cv::Mat& linear16,
    const cv::Mat& segmap,
    float exposure_ev,
    const SemanticToneMappingConfig& config,
    const cv::Mat& gt = cv::Mat());

} // namespace myslam

#endif // MYSLAM_TONEMAPPING_H
