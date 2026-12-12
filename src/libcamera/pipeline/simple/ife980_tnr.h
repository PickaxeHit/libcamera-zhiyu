/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Zero-copy headless OpenGL ES 3.0 feedback-free FIR temporal denoiser (TNR),
 * edge-guided UV false-color suppression (FCS), noise-gated sharpening, and
 * direct NV12->YUYV shader packer for SM8750 IFE980 DMA-BUF frames on Adreno.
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
	 * Runs optional low-light FIR TNR + UV false-color suppression in-place
	 * on an NV12 DMA-BUF FrameBuffer.
	 */
	bool process(FrameBuffer *buffer, double gainX, bool allowTnr = true);

	/*
	 * Runs optional low-light FIR TNR + UV FCS + sharpening on inputNv12
	 * and packs directly into an output YUYV DMA-BUF FrameBuffer on GPU.
	 */
	bool processToYuyv(FrameBuffer *inputNv12, FrameBuffer *outputYuyv,
			   uint32_t yuyvStride, double gainX, bool runTnr);

	bool isEnabled() const { return enabled_; }
	double lastGpuMs() const { return lastGpuMs_; }

private:
	struct Impl;
	Impl *impl_ = nullptr;

	static constexpr int kRingSize = 3;

	uint32_t width_ = 0;
	uint32_t height_ = 0;
	uint32_t stride_ = 0;
	bool enabled_ = true;
	double tnrGainThreshold_ = 3.5;
	int fcsMode_ = 2; /* 0=off, 1=3x3 UV median, 2=3x3 UV median + edge FCS */
	bool initAttempted_ = false;
	int ringHead_ = 0;
	int ringCount_ = 0;
	double lastGpuMs_ = 0.0;

	bool initGl(bool allowWhenDisabled = false);
	void releaseGl();
};

} /* namespace libcamera */
