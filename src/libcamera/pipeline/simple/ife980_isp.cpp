/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Hardware 3A (AEC/AWB) and IQ controller for SM8750 IFE980 FD pipeline.
 */

#include "ife980_isp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <linux/videodev2.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <libcamera/base/log.h>
#include <libcamera/controls.h>

#include "libcamera/internal/camera_sensor.h"
#include "libcamera/internal/v4l2_subdevice.h"

namespace libcamera {

LOG_DEFINE_CATEGORY(Ife980Isp)

namespace {

constexpr uint32_t kCidCc131 = V4L2_CID_USER_BASE + 0x1000;
constexpr uint32_t kCidGlut160Enable = V4L2_CID_USER_BASE + 0x1002;
constexpr uint32_t kCidLsc502Enable = V4L2_CID_USER_BASE + 0x1003;
constexpr uint32_t kCidLsc502Mesh = V4L2_CID_USER_BASE + 0x1004;
constexpr uint32_t kCidAeBgStats = V4L2_CID_USER_BASE + 0x1005;
constexpr uint32_t kCidAbf451Strength = V4L2_CID_USER_BASE + 0x1006;

constexpr uint32_t kAeBgCells = 256;
constexpr uint32_t kAeBgCellWords = 20;
constexpr uint32_t kAeBgWords = kAeBgCells * kAeBgCellWords;

constexpr uint32_t kLscW = 17;
constexpr uint32_t kLscH = 13;
constexpr uint32_t kLscNodes = kLscW * kLscH;

uint32_t s12(double v)
{
	int iv = static_cast<int>(std::lround(v));
	iv = std::clamp(iv, -2048, 2047);
	return static_cast<uint32_t>(iv) & 0xfffU;
}

} /* namespace */

int Ife980Isp::setExtCtrlInt(uint32_t id, int32_t val)
{
	if (fd_ < 0)
		return -ENODEV;

	struct v4l2_ext_control ctrl{};
	ctrl.id = id;
	ctrl.value = val;

	struct v4l2_ext_controls ctrls{};
	ctrls.which = V4L2_CTRL_WHICH_CUR_VAL;
	ctrls.count = 1;
	ctrls.controls = &ctrl;

	return ::ioctl(fd_, VIDIOC_S_EXT_CTRLS, &ctrls);
}

int Ife980Isp::setExtCtrlPtr(uint32_t id, void *ptr, uint32_t size)
{
	if (fd_ < 0)
		return -ENODEV;

	struct v4l2_ext_control ctrl{};
	ctrl.id = id;
	ctrl.size = size;
	ctrl.ptr = ptr;

	struct v4l2_ext_controls ctrls{};
	ctrls.which = V4L2_CTRL_WHICH_CUR_VAL;
	ctrls.count = 1;
	ctrls.controls = &ctrl;

	return ::ioctl(fd_, VIDIOC_S_EXT_CTRLS, &ctrls);
}

int Ife980Isp::getExtCtrlPtr(uint32_t id, void *ptr, uint32_t size)
{
	if (fd_ < 0)
		return -ENODEV;

	struct v4l2_ext_control ctrl{};
	ctrl.id = id;
	ctrl.size = size;
	ctrl.ptr = ptr;

	struct v4l2_ext_controls ctrls{};
	ctrls.which = V4L2_CTRL_WHICH_CUR_VAL;
	ctrls.count = 1;
	ctrls.controls = &ctrl;

	return ::ioctl(fd_, VIDIOC_G_EXT_CTRLS, &ctrls);
}

void Ife980Isp::programLsc502()
{
	std::array<uint16_t, 4 * kLscNodes> mesh{};
	constexpr double kCornerBoost = 0.20;
	const double cx = (kLscW - 1) * 0.5;
	const double cy = (kLscH - 1) * 0.5;

	for (uint32_t y = 0; y < kLscH; ++y) {
		for (uint32_t x = 0; x < kLscW; ++x) {
			double dx = (x - cx) / cx;
			double dy = (y - cy) / cy;
			double r2 = std::min(1.0, (dx * dx + dy * dy) * 0.5);
			uint16_t g = static_cast<uint16_t>(
				std::lround(1024.0 * (1.0 + kCornerBoost * r2)));
			g = std::clamp<uint16_t>(g, 1024, 16383);
			uint32_t idx = y * kLscW + x;
			mesh[0 * kLscNodes + idx] = g;
			mesh[1 * kLscNodes + idx] = g;
			mesh[2 * kLscNodes + idx] = g;
			mesh[3 * kLscNodes + idx] = g;
		}
	}

	setExtCtrlPtr(kCidLsc502Mesh, mesh.data(), sizeof(mesh));
	setExtCtrlInt(kCidLsc502Enable, 1);
}

void Ife980Isp::programCc131(double rGain, double bGain)
{
	/*
	 * Mild natural CCM in [R, G, B] row order, multiplied by diag(rGain, 1, bGain),
	 * then packed into IFE980 CC131 column-major [G_in, B_in, R_in] -> [G_out, B_out, R_out]
	 * with Q8 (256 = 1.0x, q_factor = 1).
	 */
	constexpr double ccm[3][3] = {
		{  1.12, -0.06, -0.06 },
		{ -0.04,  1.10, -0.06 },
		{ -0.04, -0.08,  1.12 },
	};
	const double wb[3] = { rGain, 1.0, bGain };

	double m[3][3];
	for (int r = 0; r < 3; ++r)
		for (int c = 0; c < 3; ++c)
			m[r][c] = ccm[r][c] * wb[c] * 256.0;

	/* Map [G=1, B=2, R=0] */
	constexpr int order[3] = { 1, 2, 0 };
	std::array<uint32_t, 10> words{};
	for (int colIdx = 0; colIdx < 3; ++colIdx) {
		int inCh = order[colIdx];
		uint32_t cg = s12(m[1][inCh]); /* G_out */
		uint32_t cb = s12(m[2][inCh]); /* B_out */
		uint32_t cr = s12(m[0][inCh]); /* R_out */
		words[colIdx * 2 + 0] = cg | (cb << 16);
		words[colIdx * 2 + 1] = cr;
	}
	words[6] = 0; /* offset G */
	words[7] = 0; /* offset B */
	words[8] = 0; /* offset R */
	words[9] = 1; /* q_factor = 1 (Q8) */

	setExtCtrlPtr(kCidCc131, words.data(), sizeof(words));
}

void Ife980Isp::updateAbf(double gainX)
{
	int32_t strength = static_cast<int32_t>(std::lround(14.0 + 4.5 * gainX));
	strength = std::clamp(strength, 16, 80);
	if (lastAbf_ < 0 || std::abs(strength - lastAbf_) >= 4) {
		setExtCtrlInt(kCidAbf451Strength, strength);
		lastAbf_ = strength;
	}
}

void Ife980Isp::start(CameraSensor *sensor, V4L2Subdevice *vfePix)
{
	sensor_ = sensor;
	vfePix_ = vfePix;
	frameCount_ = 0;
	lastAbf_ = -1;
	curRGain_ = 1.85;
	curBGain_ = 1.45;

	if (fd_ >= 0) {
		::close(fd_);
		fd_ = -1;
	}

	if (!sensor_ || !vfePix_) {
		active_ = false;
		return;
	}

	fd_ = ::open(vfePix_->deviceNode().c_str(), O_RDWR);
	if (fd_ < 0) {
		LOG(Ife980Isp, Error) << "Failed to open " << vfePix_->deviceNode();
		active_ = false;
		return;
	}

	const ControlInfoMap &ctrls = sensor_->controls();
	auto expIt = ctrls.find(V4L2_CID_EXPOSURE);
	if (expIt != ctrls.end()) {
		expMin_ = std::max(1, expIt->second.min().get<int32_t>());
		expMax_ = std::max(expMin_, expIt->second.max().get<int32_t>());
	}
	auto gainIt = ctrls.find(V4L2_CID_ANALOGUE_GAIN);
	if (gainIt != ctrls.end()) {
		gainMin_ = std::max(1, gainIt->second.min().get<int32_t>());
		gainMax_ = std::max(gainMin_, gainIt->second.max().get<int32_t>());
	}

	std::string model = sensor_->model();
	if (model.find("gc08a8") != std::string::npos) {
		unityGain_ = 1024.0;
		swapRb_ = true;
	} else {
		unityGain_ = 128.0;
		swapRb_ = false;
	}

	/* Read current sensor exposure/gain as starting point. */
	const std::array<uint32_t, 2> ctrlIds = { V4L2_CID_EXPOSURE, V4L2_CID_ANALOGUE_GAIN };
	ControlList cur = sensor_->getControls(ctrlIds);
	if (cur.contains(V4L2_CID_EXPOSURE))
		curExp_ = std::clamp(cur.get(V4L2_CID_EXPOSURE).get<int32_t>(), expMin_, expMax_);
	else
		curExp_ = std::clamp(expMax_ / 2, expMin_, expMax_);

	if (cur.contains(V4L2_CID_ANALOGUE_GAIN))
		curGain_ = std::clamp(cur.get(V4L2_CID_ANALOGUE_GAIN).get<int32_t>(), gainMin_, gainMax_);
	else
		curGain_ = std::clamp(static_cast<int32_t>(unityGain_ * 2.0), gainMin_, gainMax_);

	/* Enable GLUT160, LSC502, initial CC131, and gain-linked ABF451. */
	setExtCtrlInt(kCidGlut160Enable, 1);
	programLsc502();
	programCc131(curRGain_, curBGain_);
	updateAbf(curGain_ / unityGain_);

	active_ = true;
	LOG(Ife980Isp, Info)
		<< "Started IFE980 hardware 3A for " << model
		<< " exp=[" << expMin_ << ".." << expMax_ << "] cur=" << curExp_
		<< " gain=[" << gainMin_ << ".." << gainMax_ << "] cur=" << curGain_
		<< " unity=" << unityGain_;
}

Ife980Isp::~Ife980Isp()
{
	stop();
}

void Ife980Isp::stop()
{
	active_ = false;
	if (fd_ >= 0) {
		::close(fd_);
		fd_ = -1;
	}
	sensor_ = nullptr;
	vfePix_ = nullptr;
}

void Ife980Isp::processFrame()
{
	if (!active_ || !sensor_ || !vfePix_)
		return;

	++frameCount_;

	std::array<uint32_t, kAeBgWords> stats{};
	if (getExtCtrlPtr(kCidAeBgStats, stats.data(), sizeof(stats)) < 0)
		return;

	double wYSum = 0.0;
	double wTotal = 0.0;
	double rSum = 0.0, gSum = 0.0, bSum = 0.0;
	double awbWeight = 0.0;
	uint64_t totalPix = 0;
	uint64_t satPix = 0;

	for (uint32_t idx = 0; idx < kAeBgCells; ++idx) {
		const uint32_t *c = &stats[idx * kAeBgCellWords];
		uint32_t cntR = c[1] >> 16;
		uint32_t cntGr = c[3] >> 16;
		uint32_t cntGb = c[5] >> 16;
		uint32_t cntB = c[7] >> 16;
		uint32_t cntY = c[9] >> 16;
		uint32_t satY = c[19] >> 16;

		totalPix += cntY + satY;
		satPix += satY;

		if (cntY == 0)
			continue;

		double yCell = static_cast<double>(c[8]) / static_cast<double>(cntY);

		/* Center-weighted AE (2.0x in inner 8x8, 1.0x outer). */
		uint32_t row = idx / 16;
		uint32_t col = idx % 16;
		double w = (row >= 4 && row < 12 && col >= 4 && col < 12) ? 2.0 : 1.0;
		wYSum += yCell * w;
		wTotal += w;

		/* AWB from non-saturated, non-black cells. */
		if (cntR > 0 && cntGr > 0 && cntGb > 0 && cntB > 0 &&
		    yCell > 120.0 && yCell < 12000.0 && satY * 10 < cntY) {
			double rCell = static_cast<double>(c[0]) / cntR;
			double gCell = 0.5 * (static_cast<double>(c[2]) / cntGr +
					      static_cast<double>(c[4]) / cntGb);
			double bCell = static_cast<double>(c[6]) / cntB;
			if (swapRb_)
				std::swap(rCell, bCell);
			rSum += rCell;
			gSum += gCell;
			bSum += bCell;
			awbWeight += 1.0;
		}
	}

	if (wTotal <= 0.0 || totalPix == 0)
		return;

	/* 1. AWB update (every frame, EMA smoothed). */
	if (awbWeight >= 4.0 && rSum > 1.0 && bSum > 1.0) {
		double rTarget = std::clamp(gSum / rSum, 1.05, 2.80);
		double bTarget = std::clamp(gSum / bSum, 1.05, 2.60);
		double alpha = (frameCount_ <= 4) ? 0.5 : 0.25;
		curRGain_ = (1.0 - alpha) * curRGain_ + alpha * rTarget;
		curBGain_ = (1.0 - alpha) * curBGain_ + alpha * bTarget;
		programCc131(curRGain_, curBGain_);
	}

	/* 2. AEC update (every 2 frames to respect 2-frame sensor latency). */
	if ((frameCount_ % 2) != 0)
		return;

	double yMean = std::max(1.0, wYSum / wTotal);
	double satFrac = static_cast<double>(satPix) / static_cast<double>(totalPix);

	/* Target ~2200 in 14-bit linear (~13.4% linear -> ~105/255 sRGB). */
	double yTarget = 2200.0;
	if (satFrac > 0.015) {
		double backoff = std::max(0.45, 1.0 - (satFrac - 0.015) * 8.0);
		yTarget *= backoff;
	}

	double ratio = yTarget / yMean;
	if (ratio >= 0.94 && ratio <= 1.06)
		return;

	double step = std::clamp(std::pow(ratio, 0.5), 0.70, 1.45);
	double curGainX = static_cast<double>(curGain_) / unityGain_;
	double totalExp = static_cast<double>(curExp_) * curGainX * step;

	/* Exposure-first, gain-second strategy to minimize sensor noise. */
	int32_t newExp = std::clamp(static_cast<int32_t>(std::lround(totalExp)),
				    expMin_, expMax_);
	double minGainX = static_cast<double>(gainMin_) / unityGain_;
	double maxGainX = static_cast<double>(gainMax_) / unityGain_;
	double newGainX = std::clamp(totalExp / std::max(1, newExp), minGainX, maxGainX);
	int32_t newGain = std::clamp(static_cast<int32_t>(std::lround(newGainX * unityGain_)),
				     gainMin_, gainMax_);

	if (newExp != curExp_ || newGain != curGain_) {
		ControlList ctrls(sensor_->controls());
		ctrls.set(V4L2_CID_EXPOSURE, newExp);
		ctrls.set(V4L2_CID_ANALOGUE_GAIN, newGain);
		if (sensor_->setControls(&ctrls) == 0) {
			curExp_ = newExp;
			curGain_ = newGain;
			updateAbf(static_cast<double>(curGain_) / unityGain_);
		}
	}

	if (frameCount_ <= 12 || (frameCount_ % 30) == 0) {
		LOG(Ife980Isp, Debug)
			<< "frame=" << frameCount_
			<< " y=" << static_cast<int>(yMean)
			<< " sat=" << static_cast<int>(satFrac * 1000) / 10.0 << "%"
			<< " exp=" << curExp_
			<< " gain=" << curGain_
			<< " awb=(" << curRGain_ << "," << curBGain_ << ")"
			<< " abf=" << lastAbf_;
	}
}

} /* namespace libcamera */
