/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Zero-copy headless OpenGL ES 3.0 motion-adaptive temporal denoiser (TNR),
 * noise-gated sharpening, and direct NV12->YUYV shader packer for SM8750
 * IFE980 DMA-BUF frames on Adreno 830.
 */

#pragma once

#include <cstdint>

namespace libcamera {

class FrameBuffer;

class Ife980GpuTnr
{
public:
	Ife980GpuTnr();
	~Ife980GpuTnr();

	void configure(uint32_t width, uint32_t height, uint32_t stride);
	void resetHistory();
	void stop();

	/*
	 * Runs motion-adaptive temporal denoising + sharpening in-place on an
	 * NV12 DMA-BUF FrameBuffer.
	 */
	bool process(FrameBuffer *buffer, double gainX);

	/*
	 * Runs optional TNR + sharpening on inputNv12 and packs directly into
	 * an output YUYV DMA-BUF FrameBuffer on Adreno GPU (zero CPU copy).
	 */
	bool processToYuyv(FrameBuffer *inputNv12, FrameBuffer *outputYuyv,
			   uint32_t yuyvStride, double gainX, bool runTnr);

	bool isEnabled() const { return enabled_; }
	double lastGpuMs() const { return lastGpuMs_; }

private:
	struct Impl;
	Impl *impl_ = nullptr;

	uint32_t width_ = 0;
	uint32_t height_ = 0;
	uint32_t stride_ = 0;
	bool enabled_ = true;
	bool initAttempted_ = false;
	bool hasHistory_ = false;
	int curIdx_ = 0;
	double lastGpuMs_ = 0.0;

	bool initGl(bool allowWhenDisabled = false);
	void releaseGl();
};

} /* namespace libcamera */
