// darkspot.cpp — finds dark (bruised / rotting) patches on a piece of fruit.
//
// Built as a shared library (libdarkspot.so) and called from Python through
// ctypes (see backend/freshness/darkspot.py). The function signature below is
// plain C so ctypes can call it without any binding generator.
//
// Pipeline:
//   1. Blur and convert BGR -> HSV.
//   2. Fruit mask: Otsu threshold on the saturation channel (fruit skin is
//      usually more saturated than the background), then morphological
//      close/open and keep the largest connected blob.
//   3. Dark spots: pixels inside the fruit whose brightness (V) is well below
//      the fruit's median brightness. Tiny specks are removed by an opening
//      and a minimum component area.
//   4. Report spot area / fruit area, number of spots, and write a mask
//      (0 = background, 1 = healthy fruit, 2 = dark spot) for the UI overlay.

#include <opencv2/imgproc.hpp>
#include <opencv2/core.hpp>
#include <algorithm>
#include <cstdint>
#include <vector>

extern "C" {

struct DarkSpotResult {
    float spot_ratio;    // spot pixels / fruit pixels, 0..1
    int32_t spot_count;  // number of separate dark regions
    int32_t fruit_pixels;
    int32_t spot_pixels;
    float median_v;      // median brightness of the fruit, 0..255
};

// Tunables, exposed so Python can tweak them without recompiling.
struct DarkSpotParams {
    float dark_factor;     // pixel is "dark" if V < dark_factor * median V
    float min_spot_frac;   // ignore spots smaller than this fraction of the fruit
    int32_t work_size;     // longest side the image is resized to before analysis
};

// Returns 0 on success, negative on bad input.
// bgr: 8-bit, 3-channel image, row stride in bytes = stride
// out_mask: w*h bytes, filled at the ORIGINAL resolution (may be nullptr)
int analyze_dark_spots(const uint8_t* bgr, int w, int h, int stride,
                       const DarkSpotParams* params,
                       uint8_t* out_mask, DarkSpotResult* out) {
    if (!bgr || !out || w <= 0 || h <= 0 || stride < w * 3) return -1;

    DarkSpotParams p{0.62f, 0.0015f, 384};
    if (params) p = *params;

    // Wrap the caller's buffer without copying.
    cv::Mat src(h, w, CV_8UC3, const_cast<uint8_t*>(bgr), static_cast<size_t>(stride));

    // Work at a fixed size so thresholds behave the same for any photo.
    double scale = static_cast<double>(p.work_size) / std::max(w, h);
    cv::Mat img;
    if (scale < 1.0) cv::resize(src, img, cv::Size(), scale, scale, cv::INTER_AREA);
    else img = src.clone();

    cv::Mat blurred, hsv;
    cv::GaussianBlur(img, blurred, cv::Size(5, 5), 0);
    cv::cvtColor(blurred, hsv, cv::COLOR_BGR2HSV);
    std::vector<cv::Mat> ch;
    cv::split(hsv, ch);
    const cv::Mat& S = ch[1];
    const cv::Mat& V = ch[2];

    // --- 2. fruit mask ---------------------------------------------------
    cv::Mat fruit;
    cv::threshold(S, fruit, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    cv::Mat k7 = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7));
    cv::morphologyEx(fruit, fruit, cv::MORPH_CLOSE, k7, cv::Point(-1, -1), 2);
    cv::morphologyEx(fruit, fruit, cv::MORPH_OPEN, k7);

    // Keep only the largest blob, then fill its holes (dark spots are often
    // low-saturation, so they show up as holes in the saturation mask).
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(fruit.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    fruit.setTo(0);
    if (!contours.empty()) {
        auto biggest = std::max_element(contours.begin(), contours.end(),
            [](const auto& a, const auto& b) { return cv::contourArea(a) < cv::contourArea(b); });
        cv::drawContours(fruit, std::vector<std::vector<cv::Point>>{*biggest}, -1, 255, cv::FILLED);
    }

    int fruit_px = cv::countNonZero(fruit);
    // If segmentation failed (e.g. grey fruit on a grey table), fall back to
    // the central 70% of the frame rather than returning nothing.
    if (fruit_px < img.total() * 0.03) {
        fruit.setTo(0);
        int mx = img.cols * 15 / 100, my = img.rows * 15 / 100;
        cv::rectangle(fruit, cv::Rect(mx, my, img.cols - 2 * mx, img.rows - 2 * my), 255, cv::FILLED);
        fruit_px = cv::countNonZero(fruit);
    }

    // --- 3. dark spots ---------------------------------------------------
    // Median brightness of the fruit via a 256-bin histogram.
    int hist[256] = {0};
    for (int y = 0; y < V.rows; ++y) {
        const uint8_t* vr = V.ptr<uint8_t>(y);
        const uint8_t* fr = fruit.ptr<uint8_t>(y);
        for (int x = 0; x < V.cols; ++x) if (fr[x]) ++hist[vr[x]];
    }
    int median = 0, acc = 0;
    for (; median < 256; ++median) { acc += hist[median]; if (acc * 2 >= fruit_px) break; }

    cv::Mat dark;
    cv::threshold(V, dark, p.dark_factor * median, 255, cv::THRESH_BINARY_INV);
    // Ignore a thin rim at the fruit edge: shadows and curvature make the
    // edge darker even on perfectly fresh fruit.
    cv::Mat inner;
    cv::erode(fruit, inner, k7, cv::Point(-1, -1), 2);
    cv::bitwise_and(dark, inner, dark);
    cv::Mat k3 = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    cv::morphologyEx(dark, dark, cv::MORPH_OPEN, k3);

    // Drop components smaller than min_spot_frac of the fruit.
    cv::Mat labels, stats, cents;
    int n = cv::connectedComponentsWithStats(dark, labels, stats, cents, 8);
    int min_area = std::max(4, static_cast<int>(p.min_spot_frac * fruit_px));
    int spots = 0, spot_px = 0;
    std::vector<uint8_t> keep(n, 0);
    for (int i = 1; i < n; ++i) {
        int a = stats.at<int>(i, cv::CC_STAT_AREA);
        if (a >= min_area) { keep[i] = 1; ++spots; spot_px += a; }
    }

    // --- 4. outputs ------------------------------------------------------
    out->fruit_pixels = fruit_px;
    out->spot_pixels = spot_px;
    out->spot_count = spots;
    out->spot_ratio = fruit_px > 0 ? static_cast<float>(spot_px) / fruit_px : 0.f;
    out->median_v = static_cast<float>(median);

    if (out_mask) {
        cv::Mat small(img.size(), CV_8UC1, cv::Scalar(0));
        for (int y = 0; y < small.rows; ++y) {
            uint8_t* mr = small.ptr<uint8_t>(y);
            const uint8_t* fr = fruit.ptr<uint8_t>(y);
            const int* lr = labels.ptr<int>(y);
            for (int x = 0; x < small.cols; ++x)
                mr[x] = keep[lr[x]] ? 2 : (fr[x] ? 1 : 0);
        }
        cv::Mat full(h, w, CV_8UC1, out_mask);
        cv::resize(small, full, full.size(), 0, 0, cv::INTER_NEAREST);
    }
    return 0;
}

}  // extern "C"
