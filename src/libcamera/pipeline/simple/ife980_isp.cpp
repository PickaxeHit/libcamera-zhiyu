/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Hardware 3A (AEC/AWB/CDAF), IQ controller, and Adreno GPU TNR for SM8750 IFE980.
 */

#include "ife980_isp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <libcamera/base/log.h>
#include <libcamera/controls.h>
#include <libcamera/framebuffer.h>

#include "libcamera/internal/camera_lens.h"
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

	constexpr int order[3] = { 1, 2, 0 };
	std::array<uint32_t, 10> words{};
	for (int colIdx = 0; colIdx < 3; ++colIdx) {
		int inCh = order[colIdx];
		uint32_t cg = s12(m[1][inCh]);
		uint32_t cb = s12(m[2][inCh]);
		uint32_t cr = s12(m[0][inCh]);
		words[colIdx * 2 + 0] = cg | (cb << 16);
		words[colIdx * 2 + 1] = cr;
	}
	words[6] = 0;
	words[7] = 0;
	words[8] = 0;
	words[9] = 1;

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

void Ife980Isp::configure(const Size &size, uint32_t stride)
{
	width_ = size.width;
	height_ = size.height;
	stride_ = stride ? stride : size.width;
	tnr_.configure(width_, height_, stride_);
}

void Ife980Isp::initAf()
{
	lens_ = sensor_ ? sensor_->focusLens() : nullptr;
	afSamples_.clear();
	afRetriggerCount_ = 0;
	afBestFom_ = -1.0;

	if (!lens_) {
		afState_ = AfState::Disabled;
		return;
	}

	const ControlInfoMap &lctrls = lens_->controls();
	auto it = lctrls.find(V4L2_CID_FOCUS_ABSOLUTE);
	if (it != lctrls.end()) {
		focusMin_ = it->second.min().get<int32_t>();
		focusMax_ = it->second.max().get<int32_t>();
	} else {
		focusMin_ = 0;
		focusMax_ = 400;
	}

	int32_t span = std::max(1, focusMax_ - focusMin_);
	afStep_ = std::max(8, span / 12);
	afTargetPos_ = focusMin_ + std::min(16, span / 10);
	afEndPos_ = focusMax_ - std::min(16, span / 10);
	afBestPos_ = (focusMin_ + focusMax_) / 2;
	curFocus_ = afTargetPos_;
	lens_->setFocusPosition(curFocus_);
	afWaitFrames_ = 3; /* initial settle after power-on */
	afState_ = AfState::CoarseScan;

	LOG(Ife980Isp, Info)
		<< "Enabled VCM CDAF on " << lens_->model()
		<< " range=[" << focusMin_ << ".." << focusMax_ << "]"
		<< " coarseStep=" << afStep_;
}

bool Ife980Isp::measureContrast(FrameBuffer *buffer, double &fom, double &meanY)
{
	if (!buffer || buffer->planes().empty() || width_ < 64 || height_ < 64)
		return false;

	const int fd = buffer->planes()[0].fd.get();
	const size_t yBytes = static_cast<size_t>(stride_) * height_;
	if (fd < 0 || yBytes == 0)
		return false;

	struct dma_buf_sync syncStart{ DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ };
	::ioctl(fd, DMA_BUF_IOCTL_SYNC, &syncStart);

	void *map = ::mmap(nullptr, yBytes, PROT_READ, MAP_SHARED, fd, 0);
	if (map == MAP_FAILED) {
		struct dma_buf_sync syncEnd{ DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ };
		::ioctl(fd, DMA_BUF_IOCTL_SYNC, &syncEnd);
		return false;
	}

	const uint8_t *yPtr = static_cast<const uint8_t *>(map);
	const uint32_t x0 = std::max<uint32_t>(4, (width_ * 30) / 100);
	const uint32_t x1 = std::min<uint32_t>(width_ - 4, (width_ * 70) / 100);
	const uint32_t y0 = std::max<uint32_t>(4, (height_ * 30) / 100);
	const uint32_t y1 = std::min<uint32_t>(height_ - 4, (height_ * 70) / 100);

	uint64_t gradSum = 0;
	uint64_t lumaSum = 0;
	uint64_t count = 0;

	for (uint32_t y = y0; y < y1; y += 4) {
		const uint8_t *row = yPtr + static_cast<size_t>(y) * stride_;
		const uint8_t *rowUp = yPtr + static_cast<size_t>(y - 2) * stride_;
		const uint8_t *rowDn = yPtr + static_cast<size_t>(y + 2) * stride_;
		for (uint32_t x = x0; x < x1; x += 4) {
			int gx = static_cast<int>(row[x + 2]) - static_cast<int>(row[x - 2]);
			int gy = static_cast<int>(rowDn[x]) - static_cast<int>(rowUp[x]);
			gradSum += static_cast<uint64_t>(gx * gx + gy * gy);
			lumaSum += row[x];
			++count;
		}
	}

	::munmap(map, yBytes);
	struct dma_buf_sync syncEnd{ DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ };
	::ioctl(fd, DMA_BUF_IOCTL_SYNC, &syncEnd);

	if (count == 0)
		return false;

	meanY = static_cast<double>(lumaSum) / static_cast<double>(count);
	double meanGrad = static_cast<double>(gradSum) / static_cast<double>(count);
	/* Exposure-invariant normalized gradient energy */
	fom = (meanGrad / std::max(meanY * meanY, 100.0)) * 10000.0;
	return true;
}

void Ife980Isp::stepAf(FrameBuffer *buffer)
{
	if (afState_ == AfState::Disabled || !lens_)
		return;

	if (afWaitFrames_ > 0) {
		--afWaitFrames_;
		return;
	}

	if (afState_ == AfState::Locked && (frameCount_ % 4) != 0)
		return;

	double fom = 0.0;
	double meanY = 0.0;
	if (!measureContrast(buffer, fom, meanY))
		return;

	if (afState_ == AfState::CoarseScan) {
		if (fom > afBestFom_) {
			afBestFom_ = fom;
			afBestPos_ = curFocus_;
		}
		int32_t nextPos = curFocus_ + afStep_;
		if (nextPos <= afEndPos_) {
			curFocus_ = nextPos;
			lens_->setFocusPosition(curFocus_);
			afWaitFrames_ = 2;
		} else {
			/* Transition to FineScan around bestCoarsePos */
			int32_t fineStep = std::max(4, afStep_ / 4);
			afStep_ = fineStep;
			afTargetPos_ = std::max(focusMin_, afBestPos_ - fineStep * 4);
			afEndPos_ = std::min(focusMax_, afBestPos_ + fineStep * 4);
			afSamples_.clear();
			afBestFom_ = -1.0;
			curFocus_ = afTargetPos_;
			lens_->setFocusPosition(curFocus_);
			afWaitFrames_ = 3;
			afState_ = AfState::FineScan;
		}
	} else if (afState_ == AfState::FineScan) {
		afSamples_.push_back({ curFocus_, fom });
		if (fom > afBestFom_) {
			afBestFom_ = fom;
			afBestPos_ = curFocus_;
		}
		int32_t nextPos = curFocus_ + afStep_;
		if (nextPos <= afEndPos_) {
			curFocus_ = nextPos;
			lens_->setFocusPosition(curFocus_);
			afWaitFrames_ = 2;
		} else {
			/* Parabolic refinement around peak sample */
			size_t bestIdx = 0;
			for (size_t i = 1; i < afSamples_.size(); ++i) {
				if (afSamples_[i].fom > afSamples_[bestIdx].fom)
					bestIdx = i;
			}
			int32_t finalPos = afSamples_[bestIdx].pos;
			if (bestIdx > 0 && bestIdx + 1 < afSamples_.size()) {
				double y0 = afSamples_[bestIdx - 1].fom;
				double y1 = afSamples_[bestIdx].fom;
				double y2 = afSamples_[bestIdx + 1].fom;
				double denom = (y0 - 2.0 * y1 + y2);
				if (std::abs(denom) > 1e-6) {
					double delta = 0.5 * (y0 - y2) / denom;
					delta = std::clamp(delta, -0.5, 0.5);
					finalPos = static_cast<int32_t>(std::lround(
						afSamples_[bestIdx].pos + delta * afStep_));
				}
			}
			finalPos = std::clamp(finalPos, focusMin_, focusMax_);
			curFocus_ = finalPos;
			lens_->setFocusPosition(curFocus_);
			afLockedFom_ = afBestFom_;
			afLockedY_ = meanY;
			afRetriggerCount_ = 0;
			afWaitFrames_ = 3;
			afState_ = AfState::Locked;
			tnr_.resetHistory();
			LOG(Ife980Isp, Info)
				<< "CDAF locked at focus_absolute=" << curFocus_
				<< " fom=" << afLockedFom_
				<< " frame=" << frameCount_;
		}
	} else if (afState_ == AfState::Locked) {
		double fomRel = (afLockedFom_ > 1.0)
					? std::abs(fom - afLockedFom_) / afLockedFom_
					: 0.0;
		double yRel = (afLockedY_ > 5.0)
				      ? std::abs(meanY - afLockedY_) / afLockedY_
				      : 0.0;
		if (fomRel > 0.25 || yRel > 0.35) {
			if (++afRetriggerCount_ >= 6) {
				LOG(Ife980Isp, Debug)
					<< "CDAF scene change detected (fom=" << fom
					<< " vs " << afLockedFom_ << "), rescanning";
				initAf();
			}
		} else {
			afRetriggerCount_ = 0;
		}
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

	setExtCtrlInt(kCidGlut160Enable, 1);
	programLsc502();
	programCc131(curRGain_, curBGain_);
	updateAbf(curGain_ / unityGain_);
	initAf();
	tnr_.resetHistory();

	active_ = true;
	LOG(Ife980Isp, Info)
		<< "Started IFE980 hardware 3A for " << model
		<< " exp=[" << expMin_ << ".." << expMax_ << "] cur=" << curExp_
		<< " gain=[" << gainMin_ << ".." << gainMax_ << "] cur=" << curGain_
		<< " unity=" << unityGain_
		<< " af=" << (lens_ ? "on" : "none")
		<< " gpu_tnr=" << (tnr_.isEnabled() ? "on" : "off");
}

Ife980Isp::~Ife980Isp()
{
	stop();
}

void Ife980Isp::stop()
{
	active_ = false;
	tnr_.stop();
	if (fd_ >= 0) {
		::close(fd_);
		fd_ = -1;
	}
	sensor_ = nullptr;
	lens_ = nullptr;
	vfePix_ = nullptr;
}

void Ife980Isp::processFrame(FrameBuffer *buffer)
{
	if (!active_ || fd_ < 0 || !sensor_)
		return;

	++frameCount_;

	/* 1. VCM CDAF runs on raw crisp NV12 Y plane before GPU TNR. */
	stepAf(buffer);

	/* 2. Zero-copy Adreno GPU temporal denoising (bypassed during active AF sweep). */
	const double gainX = static_cast<double>(curGain_) / unityGain_;
	if (afState_ == AfState::Disabled || afState_ == AfState::Locked)
		tnr_.process(buffer, gainX);

	/* 3. Read hardware AE_BG stats for AEC + AWB. */
	std::array<uint32_t, kAeBgWords> stats{};
	if (getExtCtrlPtr(kCidAeBgStats, stats.data(), sizeof(stats)) < 0)
		return;

	double wYSum = 0.0;
	double wTotal = 0.0;
	uint64_t satPix = 0;
	uint64_t totalPix = 0;

	double rSum = 0.0;
	double gSum = 0.0;
	double bSum = 0.0;
	double awbWeight = 0.0;

	for (uint32_t cell = 0; cell < kAeBgCells; ++cell) {
		const uint32_t *c = &stats[cell * kAeBgCellWords];
		uint32_t cntR = c[14];
		uint32_t cntGr = c[15];
		uint32_t cntGb = c[16];
		uint32_t cntB = c[17];
		uint32_t cntY = c[18];
		uint32_t satY = c[19];

		if (cntY == 0)
			continue;

		double yCell = static_cast<double>(c[8]) / static_cast<double>(cntY);
		uint32_t gx = cell % 16;
		uint32_t gy = cell / 16;
		double dx = (static_cast<double>(gx) - 7.5) / 7.5;
		double dy = (static_cast<double>(gy) - 7.5) / 7.5;
		double weight = 1.0 + 1.5 * std::exp(-(dx * dx + dy * dy) * 2.0);

		wYSum += yCell * weight;
		wTotal += weight;
		satPix += satY;
		totalPix += cntY;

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

	/* AWB update (every frame, EMA smoothed). */
	if (awbWeight >= 4.0 && rSum > 1.0 && bSum > 1.0) {
		double rTarget = std::clamp(gSum / rSum, 1.05, 2.80);
		double bTarget = std::clamp(gSum / bSum, 1.05, 2.60);
		double alpha = (frameCount_ <= 4) ? 0.5 : 0.25;
		curRGain_ = (1.0 - alpha) * curRGain_ + alpha * rTarget;
		curBGain_ = (1.0 - alpha) * curBGain_ + alpha * bTarget;
		programCc131(curRGain_, curBGain_);
	}

	/* AEC update (every 2 frames to respect 2-frame sensor latency). */
	if ((frameCount_ % 2) != 0)
		return;

	double yMean = std::max(1.0, wYSum / wTotal);
	double satFrac = static_cast<double>(satPix) / static_cast<double>(totalPix);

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
			<< " abf=" << lastAbf_
			<< " focus=" << curFocus_
			<< " tnr_ms=" << tnr_.lastGpuMs();
	}
}

} /* namespace libcamera */
