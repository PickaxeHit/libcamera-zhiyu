/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Qualcomm SM8750 V4L2 M2M hardware JPEG encoder (qcom-jpeg-enc) helper
 * for direct MJPEG output from the IFE980 hardware ISP pipeline.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace libcamera {

class FrameBuffer;

class Ife980JpegEncoder
{
public:
	Ife980JpegEncoder();
	~Ife980JpegEncoder();

	static bool isAvailable();

	int configure(uint32_t width, uint32_t height, uint32_t inStride,
		      int quality = 90);
	size_t encode(FrameBuffer *inBuf, FrameBuffer *outBuf);
	void stop();

private:
	static std::string findDevicePath();

	int fd_ = -1;
	bool streaming_ = false;

	uint32_t width_ = 0;
	uint32_t height_ = 0;
	uint32_t inStride_ = 0;

	uint32_t encWidth_ = 0;
	uint32_t encHeight_ = 0;
	uint32_t outBplY_ = 0;
	uint32_t outBplUV_ = 0;
	uint32_t outLenY_ = 0;
	uint32_t outLenUV_ = 0;
	uint32_t capLen_ = 0;

	void *outMapY_ = nullptr;
	void *outMapUV_ = nullptr;
	void *capMap_ = nullptr;
};

} /* namespace libcamera */
