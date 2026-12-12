/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Hardware 3A (AEC/AWB/CDAF), IQ controller, and Adreno GPU TNR for SM8750 IFE980.
 */

#pragma once

#include <cstdint>
#include <vector>

#include <libcamera/geometry.h>

#include "ife980_tnr.h"

namespace libcamera {

class CameraLens;
class CameraSensor;
class FrameBuffer;
class V4L2Subdevice;

class Ife980Isp
{
public:
	Ife980Isp() = default;
	~Ife980Isp();

	void configure(const Size &size, uint32_t stride);
	void start(CameraSensor *sensor, V4L2Subdevice *vfePix);
	void stop();
	void processFrame(FrameBuffer *buffer);

private:
	enum class AfState {
		Disabled,
		CoarseScan,
		FineScan,
		Locked,
	};

	struct AfSample {
		int32_t pos;
		double fom;
	};

	int setExtCtrlInt(uint32_t id, int32_t val);
	int setExtCtrlPtr(uint32_t id, void *ptr, uint32_t size);
	int getExtCtrlPtr(uint32_t id, void *ptr, uint32_t size);

	void programLsc502();
	void programCc131(double rGain, double bGain, double gainX);
	void programGlut160(double shadowLift, double contrast);
	void updateAbf(double gainX);

	void initAf();
	bool measureContrast(FrameBuffer *buffer, double &fom, double &meanY);
	void stepAf(FrameBuffer *buffer);

	CameraSensor *sensor_ = nullptr;
	CameraLens *lens_ = nullptr;
	V4L2Subdevice *vfePix_ = nullptr;
	int fd_ = -1;
	bool active_ = false;
	uint64_t frameCount_ = 0;

	uint32_t width_ = 0;
	uint32_t height_ = 0;
	uint32_t stride_ = 0;

	int32_t expMin_ = 4;
	int32_t expMax_ = 1170;
	int32_t gainMin_ = 128;
	int32_t gainMax_ = 1984;
	double unityGain_ = 128.0;
	bool swapRb_ = false;

	int32_t curExp_ = 600;
	int32_t curGain_ = 256;
	double curRGain_ = 1.85;
	double curBGain_ = 1.45;
	int32_t lastAbf_ = -1;
	double curShadowLift_ = 0.20;
	double curContrast_ = 0.06;
	double lastGlutLift_ = -1.0;
	bool isGc08a8_ = false;

	/* VCM Contrast-Detection Autofocus (CDAF) state */
	AfState afState_ = AfState::Disabled;
	int32_t focusMin_ = 0;
	int32_t focusMax_ = 400;
	int32_t curFocus_ = 200;
	int32_t afTargetPos_ = 0;
	int32_t afEndPos_ = 0;
	int32_t afStep_ = 32;
	int32_t afWaitFrames_ = 0;
	int32_t afBestPos_ = 200;
	double afBestFom_ = -1.0;
	double afLockedFom_ = 0.0;
	double afLockedY_ = 0.0;
	int afRetriggerCount_ = 0;
	std::vector<AfSample> afSamples_;

	/* Zero-copy Adreno GPU temporal denoiser */
	Ife980GpuTnr tnr_;
};

} /* namespace libcamera */
