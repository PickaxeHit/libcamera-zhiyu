/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Hardware 3A (AEC/AWB) and IQ controller for SM8750 IFE980 FD pipeline.
 */

#pragma once

#include <cstdint>

namespace libcamera {

class CameraSensor;
class V4L2Subdevice;

class Ife980Isp
{
public:
	Ife980Isp() = default;
	~Ife980Isp();

	void start(CameraSensor *sensor, V4L2Subdevice *vfePix);
	void stop();
	void processFrame();

private:
	int setExtCtrlInt(uint32_t id, int32_t val);
	int setExtCtrlPtr(uint32_t id, void *ptr, uint32_t size);
	int getExtCtrlPtr(uint32_t id, void *ptr, uint32_t size);

	void programLsc502();
	void programCc131(double rGain, double bGain);
	void updateAbf(double gainX);

	CameraSensor *sensor_ = nullptr;
	V4L2Subdevice *vfePix_ = nullptr;
	int fd_ = -1;
	bool active_ = false;
	bool swapRb_ = false;
	uint32_t frameCount_ = 0;

	int32_t expMin_ = 16;
	int32_t expMax_ = 2500;
	int32_t gainMin_ = 128;
	int32_t gainMax_ = 2048;
	double unityGain_ = 128.0;

	int32_t curExp_ = 1000;
	int32_t curGain_ = 256;
	double curRGain_ = 1.85;
	double curBGain_ = 1.45;
	int32_t lastAbf_ = -1;
};

} /* namespace libcamera */
