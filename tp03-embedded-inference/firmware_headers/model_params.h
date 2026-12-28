// Généré par python -m tinyml2027.quantize_motion : ne pas modifier à la main.
// Prétraitement appris sur les sessions s01, s02, s03, s04 (artifacts/motion/preprocessing.json).
#pragma once
constexpr char kModelVersion[] = "motion-local";
constexpr char kFeatureSchema[] = "log10(rms_g + 1e-6);crest_factor;dominant_hz;log10(band_power_g2 + 1e-12)";
constexpr int kNumClasses = 3;
const char* const kLabels[kNumClasses] = {"stationary", "periodic", "impact"};
constexpr float kLogEpsRms = 1e-06f;
constexpr float kLogEpsBand = 1e-12f;
const float kMean[4] = {-2.11701018f, 5.04758862f, 5.09706643f, -4.76526289f};
const float kStd[4] = {0.84942934f, 2.91114851f, 3.40857884f, 1.95359047f};
