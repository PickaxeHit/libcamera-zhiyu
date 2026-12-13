/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Hardware 3A (AEC/AWB/CDAF), IQ controller, and Adreno GPU TNR for SM8750 IFE980.
 */

#include "ife980_isp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <libcamera/base/log.h>
#include <libcamera/control_ids.h>
#include <libcamera/controls.h>
#include <libcamera/formats.h>
#include <libcamera/ipa/core_ipa_interface.h>
#include <libcamera/framebuffer.h>

#include "libcamera/internal/camera_lens.h"
#include "libcamera/internal/camera_sensor.h"
#include "libcamera/internal/v4l2_subdevice.h"

namespace libcamera {

LOG_DEFINE_CATEGORY(Ife980Isp)

namespace {

constexpr uint32_t kCidCc131 = V4L2_CID_USER_BASE + 0x1000;
constexpr uint32_t kCidGlut160Lut = V4L2_CID_USER_BASE + 0x1001;
constexpr uint32_t kCidGlut160Enable = V4L2_CID_USER_BASE + 0x1002;
constexpr uint32_t kCidLsc502Enable = V4L2_CID_USER_BASE + 0x1003;
constexpr uint32_t kCidLsc502Mesh = V4L2_CID_USER_BASE + 0x1004;
constexpr uint32_t kCidAeBgStats = V4L2_CID_USER_BASE + 0x1005;
constexpr uint32_t kCidAbf451Strength = V4L2_CID_USER_BASE + 0x1006;
constexpr uint32_t kCidWb141 = V4L2_CID_USER_BASE + 0x1007;
constexpr uint32_t kCidCafStats = V4L2_CID_USER_BASE + 0x1008;

constexpr uint32_t kAeBgCells = 256;
constexpr uint32_t kAeBgCellWords = 20;
constexpr uint32_t kAeBgWords = kAeBgCells * kAeBgCellWords;

constexpr uint32_t kCafCells = 12;
constexpr uint32_t kCafCellWords = 24;
constexpr uint32_t kCafWords = kCafCells * kCafCellWords;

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
	bool loadedCalib = false;

	/* Try loading per-sensor calibrated 17x13 RGB float .lsc table if present */
	if (sensor_) {
		std::string path = "/usr/share/libcamera/ipa/softisp/" + sensor_->model() + ".lsc";
		std::ifstream f(path, std::ios::binary);
		if (f.is_open()) {
			std::array<float, kLscNodes * 3> vals{};
			if (f.read(reinterpret_cast<char *>(vals.data()), sizeof(vals))) {
				bool ok = true;
				for (float v : vals) {
					if (!std::isfinite(v) || v <= 0.1f || v > 15.0f) {
						ok = false;
						break;
					}
				}
				if (ok) {
					for (uint32_t i = 0; i < kLscNodes; ++i) {
						uint16_t r = std::clamp<uint16_t>(static_cast<uint16_t>(std::lround(vals[i * 3 + 0] * 1024.0f)), 1024, 16383);
						uint16_t g = std::clamp<uint16_t>(static_cast<uint16_t>(std::lround(vals[i * 3 + 1] * 1024.0f)), 1024, 16383);
						uint16_t b = std::clamp<uint16_t>(static_cast<uint16_t>(std::lround(vals[i * 3 + 2] * 1024.0f)), 1024, 16383);
						mesh[0 * kLscNodes + i] = swapRb_ ? b : r;
						mesh[1 * kLscNodes + i] = g;
						mesh[2 * kLscNodes + i] = g;
						mesh[3 * kLscNodes + i] = swapRb_ ? r : b;
					}
					loadedCalib = true;
					LOG(Ife980Isp, Info) << "Loaded calibrated LSC502 table from " << path;
				}
			}
		}
	}

	if (!loadedCalib) {
		/* Per-channel radial lens shading falloff compensation */
		const double kBoostR = isGc08a8_ ? 0.24 : 0.26;
		const double kBoostG = isGc08a8_ ? 0.20 : 0.22;
		const double kBoostB = isGc08a8_ ? 0.22 : 0.24;
		const double cx = (kLscW - 1) * 0.5;
		const double cy = (kLscH - 1) * 0.5;

		for (uint32_t y = 0; y < kLscH; ++y) {
			for (uint32_t x = 0; x < kLscW; ++x) {
				double dx = (x - cx) / cx;
				double dy = (y - cy) / cy;
				double r2 = std::min(1.0, (dx * dx + dy * dy) * 0.5);
				uint16_t gr = std::clamp<uint16_t>(static_cast<uint16_t>(std::lround(1024.0 * (1.0 + kBoostR * r2))), 1024, 16383);
				uint16_t gg = std::clamp<uint16_t>(static_cast<uint16_t>(std::lround(1024.0 * (1.0 + kBoostG * r2))), 1024, 16383);
				uint16_t gb = std::clamp<uint16_t>(static_cast<uint16_t>(std::lround(1024.0 * (1.0 + kBoostB * r2))), 1024, 16383);
				uint32_t idx = y * kLscW + x;
				mesh[0 * kLscNodes + idx] = swapRb_ ? gb : gr;
				mesh[1 * kLscNodes + idx] = gg;
				mesh[2 * kLscNodes + idx] = gg;
				mesh[3 * kLscNodes + idx] = swapRb_ ? gr : gb;
			}
		}
	}

	setExtCtrlPtr(kCidLsc502Mesh, mesh.data(), sizeof(mesh));
	setExtCtrlInt(kCidLsc502Enable, 1);
}

void Ife980Isp::programCc131(double rGain, double bGain, double gainX)
{
	/* Sensor-specific daylight CCMs, smoothly softened at high ISO to suppress chroma noise */
	constexpr double ccmOv13b10[3][3] = {
		{  1.24, -0.14, -0.10 },
		{ -0.10,  1.20, -0.10 },
		{ -0.08, -0.14,  1.22 },
	};
	constexpr double ccmGc08a8[3][3] = {
		{  1.35, -0.22, -0.13 },
		{ -0.20,  1.32, -0.12 },
		{ -0.12, -0.24,  1.36 },
	};
	constexpr double ccmCalm[3][3] = {
		{  1.16, -0.08, -0.08 },
		{ -0.06,  1.14, -0.08 },
		{ -0.06, -0.09,  1.15 },
	};
	const auto &base = isGc08a8_ ? ccmGc08a8 : ccmOv13b10;
	const double t = std::clamp((gainX - 4.0) / 10.0, 0.0, 0.85);
	double ccm[3][3];
	for (int r = 0; r < 3; ++r)
		for (int c = 0; c < 3; ++c)
			ccm[r][c] = base[r][c] * (1.0 - t) + ccmCalm[r][c] * t;

	/* Apply AWB in hardware WB141 (pre-demosaic) when supported; fall back to CC131. */
	std::array<uint32_t, 3> wb141 = {
		1024U,
		static_cast<uint32_t>(std::clamp<long>(std::lround(bGain * 1024.0), 256L, 8191L)),
		static_cast<uint32_t>(std::clamp<long>(std::lround(rGain * 1024.0), 256L, 8191L)),
	};
	const bool preWbOk = (setExtCtrlPtr(kCidWb141, wb141.data(), sizeof(wb141)) == 0);
	const double wb[3] = { preWbOk ? 1.0 : rGain, 1.0, preWbOk ? 1.0 : bGain };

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


void Ife980Isp::programGlut160(double shadowLift, double contrast)
{
	/*
	 * Hardware GLUT160 adaptive Global Tone Mapping (GTM) + sRGB gamma:
	 * 64 piecewise-linear entries per channel ([G, B, R]), each packed as
	 * ((delta & 0x3ff) << 10) | (base & 0x3ff).
	 */
	std::array<int32_t, 65> pts{};
	for (int i = 0; i <= 64; ++i) {
		double x = static_cast<double>(i) / 64.0;
		/* Reinhard-style shadow lift + highlight shoulder roll-off */
		double xHdr = (x * (1.0 + shadowLift)) / (1.0 + shadowLift * x);
		/* Standard sRGB-like gamma */
		double y = std::pow(std::clamp(xHdr, 0.0, 1.0), 1.0 / 2.2);
		/* Gentle S-curve midtone contrast */
		if (contrast > 0.001) {
			double s = y * y * (3.0 - 2.0 * y);
			y = y * (1.0 - contrast) + s * contrast;
		}
		pts[i] = std::clamp<int32_t>(static_cast<int32_t>(std::lround(y * 1023.0)), 0, 1023);
	}

	std::array<uint32_t, 3 * 64> lut{};
	for (int i = 0; i < 64; ++i) {
		int32_t base = pts[i];
		int32_t delta = std::clamp(pts[i + 1] - pts[i], -512, 511);
		uint32_t packed = (static_cast<uint32_t>(delta & 0x3ff) << 10) |
				  static_cast<uint32_t>(base & 0x3ff);
		lut[0 * 64 + i] = packed;
		lut[1 * 64 + i] = packed;
		lut[2 * 64 + i] = packed;
	}

	setExtCtrlPtr(kCidGlut160Lut, lut.data(), sizeof(lut));
	setExtCtrlInt(kCidGlut160Enable, 1);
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

Ife980Isp::Ife980Isp()
	: dmaHeap_(DmaBufAllocator::DmaBufAllocatorFlag::CmaHeap |
		   DmaBufAllocator::DmaBufAllocatorFlag::SystemHeap |
		   DmaBufAllocator::DmaBufAllocatorFlag::UDmaBuf)
{
}

ControlInfoMap::Map Ife980Isp::controls(CameraSensor *sensor) const
{
	ControlInfoMap::Map ctrls;

	ctrls.emplace(&controls::AeEnable, ControlInfo(false, true, true));
	ctrls.emplace(&controls::ExposureTime, ControlInfo(100, 66666, 16666));
	ctrls.emplace(&controls::AnalogueGain, ControlInfo(1.0f, 15.5f, 2.0f));

	if (sensor && sensor->focusLens()) {
		ctrls.emplace(&controls::AfMode,
			      ControlInfo(controls::AfModeValues,
					  ControlValue(controls::AfModeContinuous)));
		ctrls.emplace(&controls::AfTrigger,
			      ControlInfo(controls::AfTriggerValues,
					  ControlValue(controls::AfTriggerCancel)));
		ctrls.emplace(&controls::LensPosition,
			      ControlInfo(0.0f, 10.0f, 5.0f));
	}

	return ctrls;
}

std::pair<uint32_t, uint32_t> Ife980Isp::strideAndFrameSize(const PixelFormat &fmt,
							    const Size &size) const
{
	if (fmt == formats::YUYV) {
		uint32_t stride = (size.width * 2 + 63U) & ~63U;
		return { stride, stride * size.height };
	}
	if (fmt == formats::MJPEG && hasHwJpeg()) {
		uint32_t frameSize = std::max<uint32_t>(size.width * size.height * 3 / 2, 262144U);
		return { size.width, frameSize };
	}
	return { 0, 0 };
}

void Ife980Isp::configure(const Size &size, uint32_t stride)
{
	width_ = size.width;
	height_ = size.height;
	stride_ = stride;
	outFormat_ = formats::NV12;
	outStride_ = stride;
	tnr_.configure(width_, height_, stride_);
}

int Ife980Isp::configureOutput(const PixelFormat &fmt, uint32_t outStride)
{
	if (fmt != formats::YUYV && fmt != formats::MJPEG)
		return -EINVAL;
	if (!dmaHeap_.isValid()) {
		LOG(Ife980Isp, Error) << "DmaBufAllocator unavailable for output";
		return -ENODEV;
	}
	outFormat_ = fmt;
	outStride_ = outStride;
	outFrameSize_ = strideAndFrameSize(fmt, Size{ width_, height_ }).second;
	if (fmt == formats::MJPEG) {
		int ret = jpeg_.configure(width_, height_, stride_);
		if (ret < 0)
			return ret;
	} else {
		jpeg_.stop();
	}
	return 0;
}

int Ife980Isp::exportBuffers(unsigned int count,
			     std::vector<std::unique_ptr<FrameBuffer>> *buffers)
{
	if (!dmaHeap_.isValid() || outFrameSize_ == 0)
		return -EINVAL;
	return dmaHeap_.exportBuffers(count, { outFrameSize_ }, buffers);
}

float Ife980Isp::focusPosToDiopters(int32_t pos) const
{
	int32_t span = std::max(1, focusMax_ - focusMin_);
	return std::clamp(10.0f * static_cast<float>(pos - focusMin_) / static_cast<float>(span),
			  0.0f, 10.0f);
}

int32_t Ife980Isp::dioptersToFocusPos(float diopters) const
{
	int32_t span = std::max(1, focusMax_ - focusMin_);
	float norm = std::clamp(diopters / 10.0f, 0.0f, 1.0f);
	return std::clamp(focusMin_ + static_cast<int32_t>(std::lround(norm * span)),
			  focusMin_, focusMax_);
}

void Ife980Isp::startCoarseScan()
{
	int32_t span = std::max(1, focusMax_ - focusMin_);
	afStep_ = std::max(16, span / 12);
	afTargetPos_ = focusMin_ + std::min(16, span / 10);
	afEndPos_ = focusMax_ - std::min(16, span / 10);
	afBestPos_ = (focusMin_ + focusMax_) / 2;
	afBestFom_ = -1.0;
	afSamples_.clear();
	curFocus_ = afTargetPos_;
	lens_->setFocusPosition(curFocus_);
	afWaitFrames_ = 2;
	afScanStartFrame_ = frameCount_;
	afState_ = AfState::CoarseScan;
}

void Ife980Isp::startFineScan(int32_t centerPos, int32_t step)
{
	afStep_ = std::max(4, step);
	afTargetPos_ = std::max(focusMin_, centerPos - afStep_ * 3);
	afEndPos_ = std::min(focusMax_, centerPos + afStep_ * 3);
	afSamples_.clear();
	afBestFom_ = -1.0;
	afBestPos_ = centerPos;
	curFocus_ = afTargetPos_;
	lens_->setFocusPosition(curFocus_);
	afWaitFrames_ = 1;
	afState_ = AfState::FineScan;
}

void Ife980Isp::initAf(bool allowHillClimb)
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

	if (afMode_ == controls::AfModeManual) {
		curFocus_ = std::clamp(curFocus_, focusMin_, focusMax_);
		lens_->setFocusPosition(curFocus_);
		afState_ = AfState::Manual;
		return;
	}

	if (allowHillClimb && hasLastGoodFocus_) {
		int32_t span = std::max(1, focusMax_ - focusMin_);
		afStep_ = std::max(16, span / 16);
		afProbeOrigin_ = std::clamp(lastGoodFocus_, focusMin_, focusMax_);
		afProbeStage_ = 0;
		afClimbSteps_ = 0;
		curFocus_ = afProbeOrigin_;
		lens_->setFocusPosition(curFocus_);
		afWaitFrames_ = 2;
		afScanStartFrame_ = frameCount_;
		afState_ = AfState::HillProbe;
		LOG(Ife980Isp, Debug)
			<< "CDAF fast hill-climb probe from focus_absolute=" << afProbeOrigin_
			<< " step=" << afStep_;
		return;
	}

	startCoarseScan();
	LOG(Ife980Isp, Info)
		<< "Enabled VCM CDAF on " << lens_->model()
		<< " range=[" << focusMin_ << ".." << focusMax_ << "]"
		<< " coarseStep=" << afStep_;
}

bool Ife980Isp::measureHwCaf(double &fom, double &meanY)
{
	if (fd_ < 0 || !hwCafSupported_)
		return false;

	std::array<uint32_t, kCafWords> caf{};
	if (getExtCtrlPtr(kCidCafStats, caf.data(), sizeof(caf)) != 0) {
		hwCafSupported_ = false;
		return false;
	}

	static constexpr std::array<double, kCafCells> kWeights = {
		0.25, 1.0, 1.0, 0.25,
		1.0,  4.0, 4.0, 1.0,
		0.25, 1.0, 1.0, 0.25,
	};

	double wFvNormSum = 0.0;
	double wYSum = 0.0;
	double wTotal = 0.0;
	uint64_t rawFvTotal = 0;

	for (uint32_t i = 0; i < kCafCells; ++i) {
		const uint32_t *c = &caf[i * kCafCellWords];
		uint32_t cnt = c[1] >> 7;
		uint32_t ySum = c[0];
		if (cnt == 0 || ySum == 0)
			continue;

		/* Four distinct H1/H2/V1/V2 bandpass filter energies per cell. */
		uint64_t fv = static_cast<uint64_t>(c[2]) +
			      static_cast<uint64_t>(c[6]) +
			      static_cast<uint64_t>(c[14]) +
			      static_cast<uint64_t>(c[18]);
		rawFvTotal += fv;

		double w = kWeights[i];
		wFvNormSum += w * (static_cast<double>(fv) / static_cast<double>(ySum));
		wYSum += w * (static_cast<double>(ySum) / static_cast<double>(cnt));
		wTotal += w;
	}

	if (wTotal <= 0.0 || rawFvTotal == 0)
		return false;

	fom = (wFvNormSum / wTotal) * 100000.0;
	meanY = (wYSum / wTotal) * 0.25;

	if (!hwCafLogged_) {
		hwCafLogged_ = true;
		LOG(Ife980Isp, Info)
			<< "Using IFE980 TFEHAF10 hardware CAF stats for VCM AF (zero-copy)";
	}
	return true;
}

bool Ife980Isp::measureContrast(FrameBuffer *buffer, double &fom, double &meanY)
{
	if (hwCafSupported_ && measureHwCaf(fom, meanY))
		return true;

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
	fom = (meanGrad / std::max(meanY * meanY, 100.0)) * 10000.0;
	return true;
}

void Ife980Isp::stepAf(FrameBuffer *buffer)
{
	if (afState_ == AfState::Disabled || !lens_)
		return;

	if (afState_ == AfState::Manual) {
		if ((frameCount_ % 4) == 0) {
			double fom = 0.0, meanY = 0.0;
			if (measureContrast(buffer, fom, meanY))
				lastFom_ = fom;
		}
		return;
	}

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
	lastFom_ = fom;

	if (afState_ == AfState::HillProbe) {
		if (afProbeStage_ == 0) {
			afProbeFom0_ = fom;
			afBestFom_ = fom;
			afBestPos_ = curFocus_;
			int32_t plusPos = std::min(focusMax_, afProbeOrigin_ + afStep_);
			if (plusPos != afProbeOrigin_) {
				afProbeStage_ = 1;
				curFocus_ = plusPos;
				lens_->setFocusPosition(curFocus_);
				afWaitFrames_ = 1;
				return;
			}
			afProbeFomPlus_ = -1.0;
			afProbeStage_ = 2;
			curFocus_ = std::max(focusMin_, afProbeOrigin_ - afStep_);
			lens_->setFocusPosition(curFocus_);
			afWaitFrames_ = 2;
		} else if (afProbeStage_ == 1) {
			afProbeFomPlus_ = fom;
			if (fom > afBestFom_) {
				afBestFom_ = fom;
				afBestPos_ = curFocus_;
			}
			if (afProbeFomPlus_ > afProbeFom0_ * 1.03) {
				afClimbDir_ = 1;
				afClimbSteps_ = 1;
				int32_t nextPos = curFocus_ + afStep_;
				if (nextPos <= focusMax_) {
					curFocus_ = nextPos;
					lens_->setFocusPosition(curFocus_);
					afWaitFrames_ = 2;
					afState_ = AfState::HillClimb;
				} else {
					startFineScan(afBestPos_, 6);
				}
				return;
			}
			int32_t minusPos = std::max(focusMin_, afProbeOrigin_ - afStep_);
			if (minusPos != afProbeOrigin_) {
				afProbeStage_ = 2;
				curFocus_ = minusPos;
				lens_->setFocusPosition(curFocus_);
				afWaitFrames_ = 1;
			} else {
				startFineScan(afBestPos_, 6);
			}
		} else {
			if (fom > afBestFom_) {
				afBestFom_ = fom;
				afBestPos_ = curFocus_;
			}
			if (fom > afProbeFom0_ * 1.03) {
				afClimbDir_ = -1;
				afClimbSteps_ = 1;
				int32_t nextPos = curFocus_ - afStep_;
				if (nextPos >= focusMin_) {
					curFocus_ = nextPos;
					lens_->setFocusPosition(curFocus_);
					afWaitFrames_ = 2;
					afState_ = AfState::HillClimb;
				} else {
					startFineScan(afBestPos_, 6);
				}
			} else if (afLockedFom_ > 10.0 && afBestFom_ < afLockedFom_ * 0.72) {
				/* Far from focus (flat blurred plateau): fall back to full sweep */
				startCoarseScan();
			} else {
				/* Peak is already near origin — tighten directly via FineScan */
				startFineScan(afBestPos_, 6);
			}
		}
	} else if (afState_ == AfState::HillClimb) {
		++afClimbSteps_;
		if (fom > afBestFom_) {
			afBestFom_ = fom;
			afBestPos_ = curFocus_;
			int32_t nextPos = curFocus_ + afClimbDir_ * afStep_;
			if (nextPos >= focusMin_ && nextPos <= focusMax_ && afClimbSteps_ < 16) {
				curFocus_ = nextPos;
				lens_->setFocusPosition(curFocus_);
				afWaitFrames_ = 2;
				return;
			}
		}
		if (fom < afBestFom_ * 0.96 || afClimbSteps_ >= 16 ||
		    curFocus_ + afClimbDir_ * afStep_ < focusMin_ ||
		    curFocus_ + afClimbDir_ * afStep_ > focusMax_) {
			if (afBestFom_ < 5.0 && afBestFom_ < afProbeFom0_ * 1.05) {
				/* Flat/out-of-focus region: fall back to full sweep */
				startCoarseScan();
			} else {
				startFineScan(afBestPos_, 6);
			}
		} else {
			curFocus_ = curFocus_ + afClimbDir_ * afStep_;
			lens_->setFocusPosition(curFocus_);
			afWaitFrames_ = 2;
		}
	} else if (afState_ == AfState::CoarseScan) {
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
			startFineScan(afBestPos_, std::max(6, afStep_ / 4));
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
			afWaitFrames_ = 1;
		} else {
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
			lastGoodFocus_ = finalPos;
			hasLastGoodFocus_ = true;
			lens_->setFocusPosition(curFocus_);
			afLockedFom_ = afBestFom_;
			afLockedY_ = meanY;
			afRetriggerCount_ = 0;
			afWaitFrames_ = 2;
			afState_ = AfState::Locked;
			tnr_.resetHistory();
			LOG(Ife980Isp, Info)
				<< "CDAF locked at focus_absolute=" << curFocus_
				<< " (" << focusPosToDiopters(curFocus_) << "D)"
				<< " fom=" << afLockedFom_
				<< " frames=" << (frameCount_ - afScanStartFrame_)
				<< " frame=" << frameCount_;
		}
	} else if (afState_ == AfState::Locked && afMode_ == controls::AfModeContinuous) {
		double fomRel = (afLockedFom_ > 1.0)
					? std::abs(fom - afLockedFom_) / afLockedFom_
					: 0.0;
		double yRel = (afLockedY_ > 5.0)
				      ? std::abs(meanY - afLockedY_) / afLockedY_
				      : 0.0;
		if (fomRel > 0.25 || yRel > 0.35) {
			if (++afRetriggerCount_ >= 5) {
				LOG(Ife980Isp, Debug)
					<< "CDAF scene change detected (fom=" << fom
					<< " vs " << afLockedFom_ << "), fast hill-climb rescan";
				initAf(true);
			}
		} else {
			afRetriggerCount_ = 0;
		}
	}
}

void Ife980Isp::queueControls(const ControlList &ctrls)
{
	if (auto ae = ctrls.get(controls::AeEnable))
		aeEnable_ = *ae;

	if (!aeEnable_ && sensor_) {
		bool changed = false;
		int32_t newExp = curExp_;
		int32_t newGain = curGain_;
		if (auto expUs = ctrls.get(controls::ExposureTime)) {
			int32_t lines = static_cast<int32_t>(
				std::lround(static_cast<double>(*expUs) / std::max(1.0, lineDurationUs_)));
			newExp = std::clamp(lines, expMin_, expMax_);
			changed = true;
		}
		if (auto gainX = ctrls.get(controls::AnalogueGain)) {
			newGain = std::clamp(static_cast<int32_t>(std::lround(*gainX * unityGain_)),
					     gainMin_, gainMax_);
			changed = true;
		}
		if (changed && (newExp != curExp_ || newGain != curGain_)) {
			ControlList sctrls(sensor_->controls());
			sctrls.set(V4L2_CID_EXPOSURE, newExp);
			sctrls.set(V4L2_CID_ANALOGUE_GAIN, newGain);
			if (sensor_->setControls(&sctrls) == 0) {
				curExp_ = newExp;
				curGain_ = newGain;
				updateAbf(static_cast<double>(curGain_) / unityGain_);
			}
		}
	}

	if (!lens_)
		return;

	if (auto mode = ctrls.get(controls::AfMode)) {
		if (*mode != afMode_) {
			afMode_ = *mode;
			if (afMode_ == controls::AfModeManual) {
				afState_ = AfState::Manual;
			} else if (afMode_ == controls::AfModeContinuous) {
				initAf(true);
			} else {
				afState_ = AfState::Locked;
			}
		}
	}

	if (afMode_ == controls::AfModeManual) {
		if (auto lp = ctrls.get(controls::LensPosition)) {
			int32_t pos = dioptersToFocusPos(*lp);
			if (pos != curFocus_) {
				curFocus_ = pos;
				lastGoodFocus_ = pos;
				hasLastGoodFocus_ = true;
				lens_->setFocusPosition(curFocus_);
				tnr_.resetHistory();
			}
		}
	} else if (auto trig = ctrls.get(controls::AfTrigger)) {
		if (*trig == controls::AfTriggerStart) {
			initAf(true);
		} else if (*trig == controls::AfTriggerCancel &&
			   afState_ != AfState::Disabled && afState_ != AfState::Manual) {
			afState_ = AfState::Locked;
		}
	}
}

void Ife980Isp::fillMetadata(ControlList *metadata) const
{
	if (!metadata)
		return;

	metadata->set(controls::ExposureTime,
		      static_cast<int32_t>(std::lround(curExp_ * lineDurationUs_)));
	metadata->set(controls::AnalogueGain,
		      static_cast<float>(curGain_ / unityGain_));

	if (lens_) {
		int32_t state = controls::AfStateIdle;
		if (afState_ == AfState::Locked)
			state = controls::AfStateFocused;
		else if (afState_ == AfState::HillProbe || afState_ == AfState::HillClimb ||
			 afState_ == AfState::CoarseScan || afState_ == AfState::FineScan)
			state = controls::AfStateScanning;
		metadata->set(controls::AfState, state);
		metadata->set(controls::LensPosition, focusPosToDiopters(curFocus_));
		metadata->set(controls::FocusFoM, static_cast<int32_t>(std::lround(lastFom_)));
	}
}

void Ife980Isp::start(CameraSensor *sensor, V4L2Subdevice *vfePix)
{
	sensor_ = sensor;
	vfePix_ = vfePix;
	frameCount_ = 0;
	lastAbf_ = -1;
	hwCafSupported_ = true;
	hwCafLogged_ = false;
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

	IPACameraSensorInfo sensorInfo{};
	if (sensor_->sensorInfo(&sensorInfo) == 0 &&
	    sensorInfo.pixelRate > 0 && sensorInfo.minLineLength > 0) {
		lineDurationUs_ = static_cast<double>(sensorInfo.minLineLength) * 1e6 /
				  static_cast<double>(sensorInfo.pixelRate);
	} else {
		lineDurationUs_ = 14.0;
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
		isGc08a8_ = true;
		unityGain_ = 1024.0;
		swapRb_ = true;
	} else {
		isGc08a8_ = false;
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

	curShadowLift_ = 0.10;
	curContrast_ = 0.12;
	lastGlutLift_ = curShadowLift_;
	programGlut160(curShadowLift_, curContrast_);
	programLsc502();
	programCc131(curRGain_, curBGain_, curGain_ / unityGain_);
	updateAbf(curGain_ / unityGain_);
	initAf(true);
	tnr_.resetHistory();

	active_ = true;
	LOG(Ife980Isp, Info)
		<< "Started IFE980 hardware 3A for " << model
		<< " out=" << outFormat_.toString()
		<< " lineUs=" << lineDurationUs_
		<< " exp=[" << expMin_ << ".." << expMax_ << "] cur=" << curExp_
		<< " gain=[" << gainMin_ << ".." << gainMax_ << "] cur=" << curGain_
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
	jpeg_.stop();
	if (fd_ >= 0) {
		::close(fd_);
		fd_ = -1;
	}
	sensor_ = nullptr;
	lens_ = nullptr;
	vfePix_ = nullptr;
}

size_t Ife980Isp::processFrame(FrameBuffer *inputBuffer,
			       FrameBuffer *outputBuffer,
			       ControlList *metadata)
{
	if (!active_ || fd_ < 0 || !sensor_)
		return 0;

	++frameCount_;

	/* 1. VCM CDAF runs on raw crisp NV12 Y plane before GPU TNR. */
	stepAf(inputBuffer);

	const bool afScanning = (afState_ == AfState::HillProbe ||
				 afState_ == AfState::HillClimb ||
				 afState_ == AfState::CoarseScan ||
				 afState_ == AfState::FineScan);

	/* 2. Zero-copy Adreno GPU TNR + sharpening (+ YUYV pack or HW JPEG encode). */
	const double gainX = static_cast<double>(curGain_) / unityGain_;
	const bool runTnr = !afScanning;
	size_t outBytes = 0;
	if (outputBuffer && outFormat_ == formats::YUYV) {
		tnr_.processToYuyv(inputBuffer, outputBuffer, outStride_, gainX, runTnr);
		outBytes = static_cast<size_t>(outStride_) * height_;
	} else {
		tnr_.process(inputBuffer, gainX, runTnr);
		if (outputBuffer && outFormat_ == formats::MJPEG)
			outBytes = jpeg_.encode(inputBuffer, outputBuffer);
	}

	fillMetadata(metadata);

	/* 3. Read hardware AE_BG stats for AEC + AWB + Adaptive GTM. */
	std::array<uint32_t, kAeBgWords> stats{};
	if (getExtCtrlPtr(kCidAeBgStats, stats.data(), sizeof(stats)) < 0)
		return outBytes;

	double wYSum = 0.0;
	double wTotal = 0.0;
	uint64_t satPix = 0;
	uint64_t totalPix = 0;

	double rSum = 0.0;
	double gSum = 0.0;
	double bSum = 0.0;
	double awbWeight = 0.0;
	std::array<double, kAeBgCells> cellYs{};
	size_t cellYCount = 0;

	for (uint32_t cell = 0; cell < kAeBgCells; ++cell) {
		const uint32_t *c = &stats[cell * kAeBgCellWords];
		uint32_t cntR = c[14] ? c[14] : (c[1] >> 16);
		uint32_t cntGr = c[15] ? c[15] : (c[3] >> 16);
		uint32_t cntGb = c[16] ? c[16] : (c[5] >> 16);
		uint32_t cntB = c[17] ? c[17] : (c[7] >> 16);
		uint32_t cntY = c[18] ? c[18] : (c[9] >> 16);
		uint32_t satY = c[18] ? c[19] : (c[9] & 0xffffU);

		if (cntY == 0)
			continue;

		double yCell = static_cast<double>(c[8]) / static_cast<double>(cntY);
		cellYs[cellYCount++] = yCell;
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
		    yCell > 40.0 && yCell < 12000.0 && satY * 10 < cntY) {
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
		return outBytes;

	/* AWB update with Planckian-locus ratio guard against single-color scenes. */
	if (awbWeight >= 4.0 && rSum > 1.0 && bSum > 1.0) {
		double rTarget = std::clamp(gSum / rSum, 1.10, 2.65);
		double bTarget = std::clamp(gSum / bSum, 1.05, 2.50);
		double rbRatio = rTarget / bTarget;
		if (rbRatio > 2.15)
			rTarget = bTarget * 2.15;
		else if (rbRatio < 0.55)
			bTarget = rTarget / 0.55;
		double alpha = (frameCount_ <= 4) ? 0.5 : 0.25;
		curRGain_ = (1.0 - alpha) * curRGain_ + alpha * rTarget;
		curBGain_ = (1.0 - alpha) * curBGain_ + alpha * bTarget;
		programCc131(curRGain_, curBGain_, gainX);
	}

	/* Hardware GLUT160 Adaptive GTM / HDR tone curve (every 4 frames). */
	if ((frameCount_ % 4) == 0 && cellYCount >= 16) {
		std::sort(cellYs.begin(), cellYs.begin() + cellYCount);
		double p50 = std::max(50.0, cellYs[cellYCount / 2]);
		double p95 = cellYs[(cellYCount * 95) / 100];
		double drRatio = p95 / p50;
		double satFracNow = static_cast<double>(satPix) / static_cast<double>(totalPix);
		double targetLift = std::clamp(0.08 + (drRatio - 2.5) * 0.12 + satFracNow * 3.0, 0.05, 0.55);
		double targetContrast = (drRatio > 3.5) ? 0.10 : 0.16;
		curShadowLift_ = 0.80 * curShadowLift_ + 0.20 * targetLift;
		curContrast_ = 0.80 * curContrast_ + 0.20 * targetContrast;
		if (lastGlutLift_ < 0.0 || std::abs(curShadowLift_ - lastGlutLift_) >= 0.03) {
			programGlut160(curShadowLift_, curContrast_);
			lastGlutLift_ = curShadowLift_;
		}
	}

	/* Freeze AEC during active AF scan so exposure changes don't shift FoM peak. */
	if (!aeEnable_ || afScanning || (frameCount_ % 2) != 0)
		return outBytes;

	double yMean = std::max(1.0, wYSum / wTotal);
	double satFrac = static_cast<double>(satPix) / static_cast<double>(totalPix);

	double yTarget = 2650.0;
	if (satFrac > 0.015) {
		double backoff = std::max(0.45, 1.0 - (satFrac - 0.015) * 8.0);
		yTarget *= backoff;
	}

	double ratio = yTarget / yMean;
	if (ratio >= 0.94 && ratio <= 1.06)
		return outBytes;

	double step = std::clamp(std::pow(ratio, 0.5), 0.70, 1.45);
	double curGainX = static_cast<double>(curGain_) / unityGain_;
	double totalExp = static_cast<double>(curExp_) * curGainX * step;

	int32_t newExp = std::clamp(static_cast<int32_t>(std::lround(totalExp)),
				    expMin_, expMax_);

	/* 50Hz indoor anti-banding: snap exposures >= 10ms to 10ms multiples. */
	if (lineDurationUs_ > 1.0) {
		double expUs = newExp * lineDurationUs_;
		if (expUs >= 10000.0) {
			double halfCycles = std::max(1.0, std::floor(expUs / 10000.0));
			int32_t snapped = static_cast<int32_t>(
				std::lround((halfCycles * 10000.0) / lineDurationUs_));
			newExp = std::clamp(snapped, expMin_, expMax_);
		}
	}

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
	return outBytes;
}

} /* namespace libcamera */
