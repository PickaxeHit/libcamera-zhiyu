/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Zero-copy headless OpenGL ES 3.0 motion-adaptive temporal denoiser (TNR)
 * for SM8750 IFE980 NV12 DMA-BUF frames on Adreno 830.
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
	 * Runs motion-adaptive temporal denoising in-place on an NV12 DMA-BUF
	 * FrameBuffer. Returns true if GPU TNR executed, false if disabled or
	 * unavailable.
	 */
	bool process(FrameBuffer *buffer, double gainX);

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

	bool initGl();
	void releaseGl();
};

} /* namespace libcamera */
