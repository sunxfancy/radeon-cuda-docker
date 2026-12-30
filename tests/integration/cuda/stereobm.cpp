// SPDX-License-Identifier: MPL-2.0
#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudastereo.hpp>
#include <iostream>

int main() {
    cv::Mat left(128, 256, CV_8U), right(128, 256, CV_8U), disparity;
    cv::RNG(42).fill(left, cv::RNG::UNIFORM, 0, 255);
    left.colRange(8, 256).copyTo(right.colRange(0, 248));
    left.colRange(0, 8).copyTo(right.colRange(248, 256));
    cv::cuda::GpuMat a(left), b(right), out;
    auto bm = cv::cuda::createStereoBM(32, 9);
    bm->compute(a, b, out);
    out.download(disparity);
    const auto roi = disparity(cv::Rect(50, 20, 186, 88));
    int hits = cv::countNonZero(roi == 8);
    std::cout << CV_VERSION << " " << hits << "/" << roi.total() << std::endl;
    return hits < 0.99 * roi.total();
}
