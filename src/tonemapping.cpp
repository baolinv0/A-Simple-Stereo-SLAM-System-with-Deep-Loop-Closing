#include "myslam/tonemapping.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace myslam{

namespace {

inline float Clamp01(float v) {
    return std::max(0.0f, std::min(1.0f, v));
}

inline float ToneMapReinhard(float x) {
    return x / (1.0f + x);
}

inline float ToneMapFilmic(float x, float white_point) {
    const float A = 0.15f;
    const float B = 0.50f;
    const float C = 0.10f;
    const float D = 0.20f;
    const float E = 0.02f;
    const float F = 0.30f;
    auto eval = [&](float v) {
        return ((v * (A * v + C * B) + D * E) / (v * (A * v + B) + D * F)) - E / F;
    };
    float mapped = eval(x);
    float white = eval(std::max(white_point, 1e-3f));
    if (white > 1e-6f) {
        mapped /= white;
    }
    return mapped;
}

inline float ToneMapScalar(float x, const SemanticToneMappingConfig& config) {
    if (config.curve == ToneMapCurve::kFilmic) {
        return ToneMapFilmic(x, config.white_point);
    }
    return ToneMapReinhard(x);
}

inline float LumaFromBgr(const cv::Vec3f& bgr) {
    const float r = bgr[2];
    const float g = bgr[1];
    const float b = bgr[0];
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

inline float ClampGain(float gain, float min_gain, float max_gain) {
    return std::max(min_gain, std::min(max_gain, gain));
}

bool ValidatePerClassVector(const std::vector<float>& v, int num_classes) {
    return v.empty() || static_cast<int>(v.size()) == num_classes;
}

} // namespace

SemanticToneMappingResult ApplySemanticToneMapping(
    const cv::Mat& linear16,
    const cv::Mat& segmap,
    float exposure_ev,
    const SemanticToneMappingConfig& config,
    const cv::Mat& gt) {
    SemanticToneMappingResult result;

    if (linear16.empty()) {
        LOG(ERROR) << "SemanticToneMapping: empty input.";
        return result;
    }
    if (linear16.type() != CV_16UC1 && linear16.type() != CV_16UC3) {
        LOG(ERROR) << "SemanticToneMapping: input must be CV_16UC1 or CV_16UC3.";
        return result;
    }
    if (!segmap.empty()) {
        if (segmap.type() != CV_8UC1 && segmap.type() != CV_16UC1) {
            LOG(ERROR) << "SemanticToneMapping: segmap must be CV_8UC1 or CV_16UC1.";
            return result;
        }
        if (segmap.rows != linear16.rows || segmap.cols != linear16.cols) {
            LOG(ERROR) << "SemanticToneMapping: segmap size mismatch.";
            return result;
        }
    }
    if (!gt.empty()) {
        if (gt.rows != linear16.rows || gt.cols != linear16.cols) {
            LOG(ERROR) << "SemanticToneMapping: GT size mismatch.";
            return result;
        }
        if (gt.channels() != 1 && gt.channels() != 3) {
            LOG(ERROR) << "SemanticToneMapping: GT must have 1 or 3 channels.";
            return result;
        }
        if (gt.depth() != CV_8U && gt.depth() != CV_16U && gt.depth() != CV_32F) {
            LOG(ERROR) << "SemanticToneMapping: GT must be CV_8U, CV_16U, or CV_32F.";
            return result;
        }
    }
    if (config.num_classes <= 0) {
        LOG(ERROR) << "SemanticToneMapping: num_classes must be positive.";
        return result;
    }
    if (!ValidatePerClassVector(config.semantic_gains, config.num_classes) ||
        !ValidatePerClassVector(config.semantic_strength, config.num_classes) ||
        !ValidatePerClassVector(config.target_luma, config.num_classes)) {
        LOG(ERROR) << "SemanticToneMapping: per-class vectors size mismatch.";
        return result;
    }

    const int channels = linear16.channels();
    const float linear_max = (config.linear_max > 1.0f) ? config.linear_max : 65535.0f;
    const float linear_scale = 1.0f / linear_max;
    const float ev_min = std::min(config.exposure_ev_min, config.exposure_ev_max);
    const float ev_max = std::max(config.exposure_ev_min, config.exposure_ev_max);
    const float ev_clamped = std::max(ev_min, std::min(ev_max, exposure_ev));
    const float exposure_scale = std::pow(2.0f, ev_clamped);
    const float max_hdr = (config.max_hdr > 0.0f) ? config.max_hdr : 0.0f;
    const bool apply_gamma = config.apply_gamma && config.gamma > 1e-6f;
    const float inv_gamma = apply_gamma ? (1.0f / config.gamma) : 1.0f;
    const float gain_min = std::min(config.min_gain, config.max_gain);
    const float gain_max = std::max(config.min_gain, config.max_gain);

    result.stats.exposure_scale = exposure_scale;

    cv::Mat gt_f;
    if (!gt.empty()) {
        double scale = 1.0;
        if (gt.depth() == CV_8U) {
            scale = 1.0 / 255.0;
        } else if (gt.depth() == CV_16U) {
            scale = 1.0 / 65535.0;
        }
        gt.convertTo(gt_f, CV_MAKETYPE(CV_32F, gt.channels()), scale);
    }

    const bool use_gt = !gt_f.empty();
    const bool use_target = !config.target_luma.empty();
    const bool use_manual_gains = !config.semantic_gains.empty();
    const bool use_strength = !config.semantic_strength.empty();

    std::vector<double> sum_base(config.num_classes, 0.0);
    std::vector<double> sum_base2(config.num_classes, 0.0);
    std::vector<double> sum_gt(config.num_classes, 0.0);
    std::vector<double> sum_base_gt(config.num_classes, 0.0);
    std::vector<int> counts(config.num_classes, 0);

    cv::Mat base_tm(linear16.rows, linear16.cols,
                    channels == 3 ? CV_32FC3 : CV_32FC1);

    for (int y = 0; y < linear16.rows; ++y) {
        const uint8_t* seg8 = nullptr;
        const uint16_t* seg16 = nullptr;
        if (!segmap.empty()) {
            if (segmap.type() == CV_8UC1) {
                seg8 = segmap.ptr<uint8_t>(y);
            } else {
                seg16 = segmap.ptr<uint16_t>(y);
            }
        }
        const float* gt_row1 = nullptr;
        const cv::Vec3f* gt_row3 = nullptr;
        if (use_gt) {
            if (gt_f.channels() == 1) {
                gt_row1 = gt_f.ptr<float>(y);
            } else {
                gt_row3 = gt_f.ptr<cv::Vec3f>(y);
            }
        }

        if (channels == 3) {
            const cv::Vec3w* src = linear16.ptr<cv::Vec3w>(y);
            cv::Vec3f* dst = base_tm.ptr<cv::Vec3f>(y);
            for (int x = 0; x < linear16.cols; ++x) {
                int label = 0;
                if (seg8) {
                    label = static_cast<int>(seg8[x]);
                } else if (seg16) {
                    label = static_cast<int>(seg16[x]);
                }
                if (label >= config.num_classes) {
                    label = config.num_classes - 1;
                }

                cv::Vec3f linear;
                linear[0] = src[x][0] * linear_scale * exposure_scale;
                linear[1] = src[x][1] * linear_scale * exposure_scale;
                linear[2] = src[x][2] * linear_scale * exposure_scale;
                if (max_hdr > 0.0f) {
                    linear[0] = std::min(linear[0], max_hdr);
                    linear[1] = std::min(linear[1], max_hdr);
                    linear[2] = std::min(linear[2], max_hdr);
                }

                cv::Vec3f tm;
                tm[0] = Clamp01(ToneMapScalar(linear[0], config));
                tm[1] = Clamp01(ToneMapScalar(linear[1], config));
                tm[2] = Clamp01(ToneMapScalar(linear[2], config));
                dst[x] = tm;

                const float base_luma = Clamp01(LumaFromBgr(tm));
                sum_base[label] += base_luma;
                sum_base2[label] += static_cast<double>(base_luma) * base_luma;
                counts[label] += 1;

                if (use_gt) {
                    float gt_luma = 0.0f;
                    if (gt_row1) {
                        gt_luma = Clamp01(gt_row1[x]);
                    } else if (gt_row3) {
                        gt_luma = Clamp01(LumaFromBgr(gt_row3[x]));
                    }
                    sum_gt[label] += gt_luma;
                    sum_base_gt[label] += static_cast<double>(base_luma) * gt_luma;
                }
            }
        } else {
            const uint16_t* src = linear16.ptr<uint16_t>(y);
            float* dst = base_tm.ptr<float>(y);
            for (int x = 0; x < linear16.cols; ++x) {
                int label = 0;
                if (seg8) {
                    label = static_cast<int>(seg8[x]);
                } else if (seg16) {
                    label = static_cast<int>(seg16[x]);
                }
                if (label >= config.num_classes) {
                    label = config.num_classes - 1;
                }

                float linear = src[x] * linear_scale * exposure_scale;
                if (max_hdr > 0.0f) {
                    linear = std::min(linear, max_hdr);
                }
                float tm = Clamp01(ToneMapScalar(linear, config));
                dst[x] = tm;

                const float base_luma = tm;
                sum_base[label] += base_luma;
                sum_base2[label] += static_cast<double>(base_luma) * base_luma;
                counts[label] += 1;

                if (use_gt) {
                    float gt_luma = 0.0f;
                    if (gt_row1) {
                        gt_luma = Clamp01(gt_row1[x]);
                    } else if (gt_row3) {
                        gt_luma = Clamp01(LumaFromBgr(gt_row3[x]));
                    }
                    sum_gt[label] += gt_luma;
                    sum_base_gt[label] += static_cast<double>(base_luma) * gt_luma;
                }
            }
        }
    }

    std::vector<float> gains(config.num_classes, 1.0f);
    std::vector<float> strengths(config.num_classes, 1.0f);
    if (use_strength) {
        strengths = config.semantic_strength;
        for (float& s : strengths) {
            s = Clamp01(s);
        }
    }

    for (int i = 0; i < config.num_classes; ++i) {
        float gain = 1.0f;
        if (use_gt && counts[i] > 0) {
            const double denom = sum_base2[i] + config.gain_regularization;
            if (denom > 1e-12) {
                gain = static_cast<float>(sum_base_gt[i] / denom);
            }
        } else if (use_target && counts[i] > 0) {
            const double mean_base = sum_base[i] / static_cast<double>(counts[i]);
            if (mean_base > 1e-6) {
                gain = config.target_luma[i] / static_cast<float>(mean_base);
            }
        }

        if (use_manual_gains) {
            gain *= config.semantic_gains[i];
        }
        gains[i] = ClampGain(gain, gain_min, gain_max);
    }

    result.stats.class_counts = counts;
    result.stats.class_gain = gains;
    result.stats.class_mean_base_luma.resize(config.num_classes, 0.0f);
    result.stats.class_mean_gt_luma.resize(config.num_classes, 0.0f);
    for (int i = 0; i < config.num_classes; ++i) {
        if (counts[i] > 0) {
            result.stats.class_mean_base_luma[i] =
                static_cast<float>(sum_base[i] / static_cast<double>(counts[i]));
            if (use_gt) {
                result.stats.class_mean_gt_luma[i] =
                    static_cast<float>(sum_gt[i] / static_cast<double>(counts[i]));
            }
        }
    }

    const bool output_16bit = config.output_16bit;
    const int output_type = output_16bit
                                ? (channels == 3 ? CV_16UC3 : CV_16UC1)
                                : (channels == 3 ? CV_8UC3 : CV_8UC1);
    result.output = cv::Mat(linear16.rows, linear16.cols, output_type);

    for (int y = 0; y < base_tm.rows; ++y) {
        const uint8_t* seg8 = nullptr;
        const uint16_t* seg16 = nullptr;
        if (!segmap.empty()) {
            if (segmap.type() == CV_8UC1) {
                seg8 = segmap.ptr<uint8_t>(y);
            } else {
                seg16 = segmap.ptr<uint16_t>(y);
            }
        }

        if (channels == 3) {
            const cv::Vec3f* src = base_tm.ptr<cv::Vec3f>(y);
            if (output_16bit) {
                cv::Vec3w* out = result.output.ptr<cv::Vec3w>(y);
                for (int x = 0; x < base_tm.cols; ++x) {
                    int label = 0;
                    if (seg8) {
                        label = static_cast<int>(seg8[x]);
                    } else if (seg16) {
                        label = static_cast<int>(seg16[x]);
                    }
                    if (label >= config.num_classes) {
                        label = config.num_classes - 1;
                    }
                    const float gain = gains[label];
                    const float strength = strengths[label];

                    cv::Vec3f base = src[x];
                    const float luma = std::max(1e-6f, LumaFromBgr(base));
                    const float target_luma = Clamp01(luma * gain);
                    const float ratio = target_luma / luma;
                    cv::Vec3f adjusted = base * ratio;
                    adjusted[0] = Clamp01(adjusted[0]);
                    adjusted[1] = Clamp01(adjusted[1]);
                    adjusted[2] = Clamp01(adjusted[2]);
                    if (strength < 1.0f) {
                        adjusted = base + (adjusted - base) * strength;
                    }
                    if (apply_gamma) {
                        adjusted[0] = std::pow(Clamp01(adjusted[0]), inv_gamma);
                        adjusted[1] = std::pow(Clamp01(adjusted[1]), inv_gamma);
                        adjusted[2] = std::pow(Clamp01(adjusted[2]), inv_gamma);
                    }

                    out[x][0] = cv::saturate_cast<uint16_t>(adjusted[0] * 65535.0f + 0.5f);
                    out[x][1] = cv::saturate_cast<uint16_t>(adjusted[1] * 65535.0f + 0.5f);
                    out[x][2] = cv::saturate_cast<uint16_t>(adjusted[2] * 65535.0f + 0.5f);
                }
            } else {
                cv::Vec3b* out = result.output.ptr<cv::Vec3b>(y);
                for (int x = 0; x < base_tm.cols; ++x) {
                    int label = 0;
                    if (seg8) {
                        label = static_cast<int>(seg8[x]);
                    } else if (seg16) {
                        label = static_cast<int>(seg16[x]);
                    }
                    if (label >= config.num_classes) {
                        label = config.num_classes - 1;
                    }
                    const float gain = gains[label];
                    const float strength = strengths[label];

                    cv::Vec3f base = src[x];
                    const float luma = std::max(1e-6f, LumaFromBgr(base));
                    const float target_luma = Clamp01(luma * gain);
                    const float ratio = target_luma / luma;
                    cv::Vec3f adjusted = base * ratio;
                    adjusted[0] = Clamp01(adjusted[0]);
                    adjusted[1] = Clamp01(adjusted[1]);
                    adjusted[2] = Clamp01(adjusted[2]);
                    if (strength < 1.0f) {
                        adjusted = base + (adjusted - base) * strength;
                    }
                    if (apply_gamma) {
                        adjusted[0] = std::pow(Clamp01(adjusted[0]), inv_gamma);
                        adjusted[1] = std::pow(Clamp01(adjusted[1]), inv_gamma);
                        adjusted[2] = std::pow(Clamp01(adjusted[2]), inv_gamma);
                    }

                    out[x][0] = cv::saturate_cast<uint8_t>(adjusted[0] * 255.0f + 0.5f);
                    out[x][1] = cv::saturate_cast<uint8_t>(adjusted[1] * 255.0f + 0.5f);
                    out[x][2] = cv::saturate_cast<uint8_t>(adjusted[2] * 255.0f + 0.5f);
                }
            }
        } else {
            const float* src = base_tm.ptr<float>(y);
            if (output_16bit) {
                uint16_t* out = result.output.ptr<uint16_t>(y);
                for (int x = 0; x < base_tm.cols; ++x) {
                    int label = 0;
                    if (seg8) {
                        label = static_cast<int>(seg8[x]);
                    } else if (seg16) {
                        label = static_cast<int>(seg16[x]);
                    }
                    if (label >= config.num_classes) {
                        label = config.num_classes - 1;
                    }
                    const float gain = gains[label];
                    const float strength = strengths[label];

                    float base = src[x];
                    float adjusted = Clamp01(base * gain);
                    if (strength < 1.0f) {
                        adjusted = base + (adjusted - base) * strength;
                    }
                    if (apply_gamma) {
                        adjusted = std::pow(Clamp01(adjusted), inv_gamma);
                    }
                    out[x] = cv::saturate_cast<uint16_t>(adjusted * 65535.0f + 0.5f);
                }
            } else {
                uint8_t* out = result.output.ptr<uint8_t>(y);
                for (int x = 0; x < base_tm.cols; ++x) {
                    int label = 0;
                    if (seg8) {
                        label = static_cast<int>(seg8[x]);
                    } else if (seg16) {
                        label = static_cast<int>(seg16[x]);
                    }
                    if (label >= config.num_classes) {
                        label = config.num_classes - 1;
                    }
                    const float gain = gains[label];
                    const float strength = strengths[label];

                    float base = src[x];
                    float adjusted = Clamp01(base * gain);
                    if (strength < 1.0f) {
                        adjusted = base + (adjusted - base) * strength;
                    }
                    if (apply_gamma) {
                        adjusted = std::pow(Clamp01(adjusted), inv_gamma);
                    }
                    out[x] = cv::saturate_cast<uint8_t>(adjusted * 255.0f + 0.5f);
                }
            }
        }
    }

    return result;
}

} // namespace myslam
