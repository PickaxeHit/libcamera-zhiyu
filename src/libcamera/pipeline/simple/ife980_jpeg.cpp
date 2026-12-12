/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Qualcomm SM8750 V4L2 M2M hardware JPEG encoder (qcom-jpeg-enc) helper
 * for direct MJPEG output from the IFE980 hardware ISP pipeline.
 */

#include "ife980_jpeg.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <libcamera/base/log.h>
#include <libcamera/framebuffer.h>

#include "libcamera/internal/mapped_framebuffer.h"

namespace libcamera {

LOG_DEFINE_CATEGORY(Ife980Jpeg)

namespace {

constexpr uint32_t kCidQcomJpegPerfLevelAuto = V4L2_CID_USER_BASE + 0x1240;

int xioctl(int fd, unsigned long req, void *arg)
{
	int ret;
	do {
		ret = ::ioctl(fd, req, arg);
	} while (ret < 0 && errno == EINTR);
	return ret;
}

void dmaBufSync(int fd, uint64_t flags)
{
	if (fd < 0)
		return;
	struct dma_buf_sync sync{};
	sync.flags = flags;
	xioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
}

} /* namespace */

Ife980JpegEncoder::Ife980JpegEncoder() = default;

Ife980JpegEncoder::~Ife980JpegEncoder()
{
	stop();
}

std::string Ife980JpegEncoder::findDevicePath()
{
	for (int i = 0; i < 64; ++i) {
		std::string path = "/dev/video" + std::to_string(i);
		int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
		if (fd < 0)
			continue;
		v4l2_capability cap{};
		bool match = false;
		if (xioctl(fd, VIDIOC_QUERYCAP, &cap) == 0) {
			if (std::strcmp(reinterpret_cast<const char *>(cap.driver),
					"qcom-jpeg-enc") == 0)
				match = true;
		}
		::close(fd);
		if (match)
			return path;
	}
	return {};
}

bool Ife980JpegEncoder::isAvailable()
{
	static const bool available = !findDevicePath().empty();
	return available;
}

int Ife980JpegEncoder::configure(uint32_t width, uint32_t height,
				 uint32_t inStride, int quality)
{
	stop();

	std::string devPath = findDevicePath();
	if (devPath.empty()) {
		LOG(Ife980Jpeg, Error) << "qcom-jpeg-enc V4L2 device not found";
		return -ENODEV;
	}

	fd_ = ::open(devPath.c_str(), O_RDWR | O_CLOEXEC);
	if (fd_ < 0) {
		int err = -errno;
		LOG(Ife980Jpeg, Error) << "Failed to open " << devPath << ": " << strerror(-err);
		return err;
	}

	width_ = width;
	height_ = height;
	inStride_ = inStride;

	v4l2_control ctrl{};
	ctrl.id = V4L2_CID_JPEG_COMPRESSION_QUALITY;
	ctrl.value = std::clamp(quality, 1, 100);
	xioctl(fd_, VIDIOC_S_CTRL, &ctrl);

	ctrl.id = kCidQcomJpegPerfLevelAuto;
	ctrl.value = 1;
	xioctl(fd_, VIDIOC_S_CTRL, &ctrl);

	v4l2_format ofmt{};
	ofmt.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
	ofmt.fmt.pix_mp.width = width;
	ofmt.fmt.pix_mp.height = height;
	ofmt.fmt.pix_mp.pixelformat = V4L2_PIX_FMT_NV12M;
	ofmt.fmt.pix_mp.num_planes = 2;
	if (xioctl(fd_, VIDIOC_S_FMT, &ofmt) < 0) {
		int err = -errno;
		LOG(Ife980Jpeg, Error) << "VIDIOC_S_FMT OUTPUT failed: " << strerror(-err);
		stop();
		return err;
	}

	encWidth_ = ofmt.fmt.pix_mp.width;
	encHeight_ = ofmt.fmt.pix_mp.height;
	outBplY_ = ofmt.fmt.pix_mp.plane_fmt[0].bytesperline;
	outBplUV_ = ofmt.fmt.pix_mp.plane_fmt[1].bytesperline;

	v4l2_format cfmt{};
	cfmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
	cfmt.fmt.pix_mp.width = encWidth_;
	cfmt.fmt.pix_mp.height = encHeight_;
	cfmt.fmt.pix_mp.pixelformat = V4L2_PIX_FMT_JPEG;
	cfmt.fmt.pix_mp.num_planes = 1;
	if (xioctl(fd_, VIDIOC_S_FMT, &cfmt) < 0) {
		int err = -errno;
		LOG(Ife980Jpeg, Error) << "VIDIOC_S_FMT CAPTURE failed: " << strerror(-err);
		stop();
		return err;
	}

	v4l2_requestbuffers req{};
	req.count = 1;
	req.memory = V4L2_MEMORY_MMAP;
	req.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
	if (xioctl(fd_, VIDIOC_REQBUFS, &req) < 0) {
		int err = -errno;
		stop();
		return err;
	}
	req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
	if (xioctl(fd_, VIDIOC_REQBUFS, &req) < 0) {
		int err = -errno;
		stop();
		return err;
	}

	v4l2_plane op[2]{};
	v4l2_buffer ob{};
	ob.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
	ob.memory = V4L2_MEMORY_MMAP;
	ob.index = 0;
	ob.m.planes = op;
	ob.length = 2;
	if (xioctl(fd_, VIDIOC_QUERYBUF, &ob) < 0) {
		int err = -errno;
		stop();
		return err;
	}

	v4l2_plane cp[1]{};
	v4l2_buffer cb{};
	cb.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
	cb.memory = V4L2_MEMORY_MMAP;
	cb.index = 0;
	cb.m.planes = cp;
	cb.length = 1;
	if (xioctl(fd_, VIDIOC_QUERYBUF, &cb) < 0) {
		int err = -errno;
		stop();
		return err;
	}

	outLenY_ = op[0].length;
	outLenUV_ = op[1].length;
	capLen_ = cp[0].length;

	outMapY_ = ::mmap(nullptr, outLenY_, PROT_READ | PROT_WRITE, MAP_SHARED,
			  fd_, op[0].m.mem_offset);
	outMapUV_ = ::mmap(nullptr, outLenUV_, PROT_READ | PROT_WRITE, MAP_SHARED,
			   fd_, op[1].m.mem_offset);
	capMap_ = ::mmap(nullptr, capLen_, PROT_READ | PROT_WRITE, MAP_SHARED,
			 fd_, cp[0].m.mem_offset);

	if (outMapY_ == MAP_FAILED || outMapUV_ == MAP_FAILED || capMap_ == MAP_FAILED) {
		if (outMapY_ == MAP_FAILED)
			outMapY_ = nullptr;
		if (outMapUV_ == MAP_FAILED)
			outMapUV_ = nullptr;
		if (capMap_ == MAP_FAILED)
			capMap_ = nullptr;
		stop();
		return -ENOMEM;
	}

	v4l2_buf_type t = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
	if (xioctl(fd_, VIDIOC_STREAMON, &t) < 0) {
		int err = -errno;
		stop();
		return err;
	}
	t = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
	if (xioctl(fd_, VIDIOC_STREAMON, &t) < 0) {
		int err = -errno;
		stop();
		return err;
	}
	streaming_ = true;

	LOG(Ife980Jpeg, Info)
		<< "Configured SM8750 HW JPEG encoder " << devPath
		<< " for " << width_ << "x" << height_
		<< " (aligned " << encWidth_ << "x" << encHeight_ << ")";
	return 0;
}

size_t Ife980JpegEncoder::encode(FrameBuffer *inBuf, FrameBuffer *outBuf)
{
	if (!streaming_ || fd_ < 0 || !inBuf || !outBuf ||
	    inBuf->planes().empty() || outBuf->planes().empty())
		return 0;

	MappedFrameBuffer inMapped(inBuf, MappedFrameBuffer::MapFlag::Read);
	if (!inMapped.isValid() || inMapped.planes().empty())
		return 0;

	const uint8_t *srcY = nullptr;
	size_t srcYLen = 0;
	const uint8_t *srcUV = nullptr;
	size_t srcUVLen = 0;

	if (inMapped.planes().size() >= 2) {
		srcY = inMapped.planes()[0].data();
		srcYLen = inMapped.planes()[0].size();
		srcUV = inMapped.planes()[1].data();
		srcUVLen = inMapped.planes()[1].size();
	} else {
		const size_t yBytes = static_cast<size_t>(inStride_) * height_;
		if (inMapped.planes()[0].size() < yBytes)
			return 0;
		srcY = inMapped.planes()[0].data();
		srcYLen = yBytes;
		srcUV = srcY + yBytes;
		srcUVLen = inMapped.planes()[0].size() - yBytes;
	}

	const int inFd0 = inBuf->planes()[0].fd.get();
	const int inFd1 = (inBuf->planes().size() >= 2) ? inBuf->planes()[1].fd.get() : -1;
	dmaBufSync(inFd0, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
	if (inFd1 >= 0 && inFd1 != inFd0)
		dmaBufSync(inFd1, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);

	uint8_t *dstY = static_cast<uint8_t *>(outMapY_);
	uint8_t *dstUV = static_cast<uint8_t *>(outMapUV_);

	const uint32_t copyW = std::min({ width_, inStride_, outBplY_ });
	for (uint32_t y = 0; y < encHeight_; ++y) {
		uint32_t sy = (y < height_) ? y : (height_ - 1);
		size_t srcOff = static_cast<size_t>(sy) * inStride_;
		size_t dstOff = static_cast<size_t>(y) * outBplY_;
		if (srcOff + copyW > srcYLen || dstOff + copyW > outLenY_)
			break;
		std::memcpy(dstY + dstOff, srcY + srcOff, copyW);
	}

	const uint32_t copyWuv = std::min({ width_, inStride_, outBplUV_ });
	const uint32_t inUvH = height_ / 2;
	const uint32_t encUvH = encHeight_ / 2;
	for (uint32_t y = 0; y < encUvH; ++y) {
		uint32_t sy = (y < inUvH) ? y : (inUvH - 1);
		size_t srcOff = static_cast<size_t>(sy) * inStride_;
		size_t dstOff = static_cast<size_t>(y) * outBplUV_;
		if (srcOff + copyWuv > srcUVLen || dstOff + copyWuv > outLenUV_)
			break;
		std::memcpy(dstUV + dstOff, srcUV + srcOff, copyWuv);
	}

	dmaBufSync(inFd0, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
	if (inFd1 >= 0 && inFd1 != inFd0)
		dmaBufSync(inFd1, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);

	v4l2_plane op[2]{};
	op[0].bytesused = outLenY_;
	op[0].length = outLenY_;
	op[1].bytesused = outLenUV_;
	op[1].length = outLenUV_;

	v4l2_buffer ob{};
	ob.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
	ob.memory = V4L2_MEMORY_MMAP;
	ob.index = 0;
	ob.m.planes = op;
	ob.length = 2;

	v4l2_plane cp[1]{};
	cp[0].length = capLen_;

	v4l2_buffer cb{};
	cb.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
	cb.memory = V4L2_MEMORY_MMAP;
	cb.index = 0;
	cb.m.planes = cp;
	cb.length = 1;

	if (xioctl(fd_, VIDIOC_QBUF, &cb) < 0 || xioctl(fd_, VIDIOC_QBUF, &ob) < 0)
		return 0;

	pollfd pfd{};
	pfd.fd = fd_;
	pfd.events = POLLIN | POLLERR;
	int pret = ::poll(&pfd, 1, 2000);
	if (pret <= 0) {
		LOG(Ife980Jpeg, Error) << "HW JPEG encode poll timeout/error: " << pret;
		return 0;
	}

	if (xioctl(fd_, VIDIOC_DQBUF, &cb) < 0 || xioctl(fd_, VIDIOC_DQBUF, &ob) < 0)
		return 0;

	MappedFrameBuffer outMapped(outBuf, MappedFrameBuffer::MapFlag::Write);
	if (!outMapped.isValid() || outMapped.planes().empty())
		return 0;

	size_t jpegBytes = std::min<size_t>(cp[0].bytesused, outMapped.planes()[0].size());
	if (jpegBytes == 0)
		return 0;

	const int outFd = outBuf->planes()[0].fd.get();
	dmaBufSync(outFd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
	std::memcpy(outMapped.planes()[0].data(), capMap_, jpegBytes);
	dmaBufSync(outFd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

	return jpegBytes;
}

void Ife980JpegEncoder::stop()
{
	if (fd_ >= 0 && streaming_) {
		v4l2_buf_type t = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
		xioctl(fd_, VIDIOC_STREAMOFF, &t);
		t = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
		xioctl(fd_, VIDIOC_STREAMOFF, &t);
		streaming_ = false;
	}
	if (outMapY_) {
		::munmap(outMapY_, outLenY_);
		outMapY_ = nullptr;
	}
	if (outMapUV_) {
		::munmap(outMapUV_, outLenUV_);
		outMapUV_ = nullptr;
	}
	if (capMap_) {
		::munmap(capMap_, capLen_);
		capMap_ = nullptr;
	}
	if (fd_ >= 0) {
		v4l2_requestbuffers req{};
		req.count = 0;
		req.memory = V4L2_MEMORY_MMAP;
		req.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
		xioctl(fd_, VIDIOC_REQBUFS, &req);
		req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
		xioctl(fd_, VIDIOC_REQBUFS, &req);
		::close(fd_);
		fd_ = -1;
	}
}

} /* namespace libcamera */
