"""Composed CV feature classes (ArUco, calibration, barcode, face detection,
timelapse, ROI tracking, Ultralytics YOLO) used by `Camera` and its subclasses.

Each class takes the parent `Camera` instance (`camObject`) as a constructor
argument and is composed onto it (e.g. `self.aruco[idName] = _Aruco(self, ...)`)
rather than inherited, so none of these need to import `Camera` itself.
"""

import inspect
import math
import os
import threading
import time
from collections import deque

import cv2
import numpy as np

import olab_utils				# A bunch of (somewhat) helpful functions and variables

from .streaming import _make_fps_dict
from .charuco import _charucoBoard


# ---- Calibration helpers (shared by the checkerboard and ChArUco paths) ----
_CHARUCO_MIN_CORNERS = 6		# a ChArUco frame is accepted only with at least this many corners

# Outlier views: RMS error over BOTH 2x the median and 1 px; dropped only if 3+ views remain.
_CALIB_OUTLIER_MEDIAN_FACTOR = 2.0
_CALIB_OUTLIER_MIN_PX        = 1.0
_CALIB_MIN_VIEWS_AFTER_DROP  = 3
_CALIB_TILT_THRESHOLD_DEG    = 20.0		# a view is "tilted" beyond this
_CALIB_COVERAGE_GRID         = 3		# 3x3 cells

# _Calibrate deque 'state' values that mark a finished run (kept by stop()).
_CALIB_TERMINAL_STATES = frozenset({'success', 'timeout', 'stopped', 'camera_off', 'error'})


def _callbackKwargNames(func):
	"""None if `func` takes **kwargs, else the frozenset of names it accepts by keyword."""
	try:
		params = inspect.signature(func).parameters.values()
	except (TypeError, ValueError):
		return frozenset()
	if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
		return None
	return frozenset(p.name for p in params
					 if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY))


def _viewReprojection(objpoints, imgpoints, rvecs, tvecs, mtx, dist):
	"""Per view: (RMS error in px, L2 norm / N -- the term summed into total_error since 0.1.0)."""
	viewRms, viewL2N = [], []
	for i in range(len(objpoints)):
		projected, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
		# Plain (N, 2) float64 for both: OpenCV versions disagree on corner array layout.
		pts1 = np.asarray(imgpoints[i], dtype=np.float64).reshape(-1, 2)
		pts2 = np.asarray(projected, dtype=np.float64).reshape(-1, 2)
		viewRms.append(float(np.sqrt(np.mean(np.sum((pts1 - pts2)**2, axis=1)))))
		viewL2N.append(float(cv2.norm(pts1, pts2, cv2.NORM_L2)/len(pts2)))
	return (viewRms, viewL2N)


def _calibrationCoverage(imgpoints, rvecs, imageSize):
	"""{'cells': fraction of a 3x3 image grid with a detected point, 'tilted_views': int}."""
	(w, h) = imageSize
	n = _CALIB_COVERAGE_GRID
	occupied = np.zeros((n, n), dtype=bool)
	for pts in imgpoints:
		pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
		occupied[np.clip((pts[:, 1] * n / h).astype(int), 0, n - 1),
				 np.clip((pts[:, 0] * n / w).astype(int), 0, n - 1)] = True
	# R[2, 2] = cos(angle between the board normal and the optical axis).
	tilted = 0
	for rvec in rvecs:
		cosTilt = abs(float(cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))[0][2, 2]))
		tilted += int(math.degrees(math.acos(min(1.0, cosTilt))) > _CALIB_TILT_THRESHOLD_DEG)
	return {'cells': float(occupied.sum()) / (n * n), 'tilted_views': tilted}


def _calibrateFromViews(objpoints, imgpoints, imageSize):
	"""cv2.calibrateCamera(), then drop outlier views and calibrate once more if any."""
	imageSize = tuple(int(v) for v in imageSize)
	collected = len(objpoints)
	(ret, mtx, dist, rvecs, tvecs) = cv2.calibrateCamera(objpoints, imgpoints, imageSize, None, None)
	(viewRms, viewL2N) = _viewReprojection(objpoints, imgpoints, rvecs, tvecs, mtx, dist)

	median = float(np.median(viewRms))
	keep = [i for (i, e) in enumerate(viewRms)
			if not ((e > _CALIB_OUTLIER_MEDIAN_FACTOR * median) and (e > _CALIB_OUTLIER_MIN_PX))]
	if (len(keep) < collected) and (len(keep) >= _CALIB_MIN_VIEWS_AFTER_DROP):
		objpoints = [objpoints[i] for i in keep]
		imgpoints = [imgpoints[i] for i in keep]
		(ret, mtx, dist, rvecs, tvecs) = cv2.calibrateCamera(objpoints, imgpoints, imageSize, None, None)
		(viewRms, viewL2N) = _viewReprojection(objpoints, imgpoints, rvecs, tvecs, mtx, dist)

	total_error = float(sum(viewL2N))
	return {'rms': float(ret), 'mtx': mtx, 'dist': dist,
			'total_error': total_error, 'mean_error': total_error/len(objpoints),
			'images_used': len(objpoints), 'images_collected': collected,
			'coverage': _calibrationCoverage(imgpoints, rvecs, imageSize)}


class _Aruco():
	"""
	Internal class for ArUco marker detection and tracking.

	This class runs in a separate thread to detect ArUco/AprilTag markers in camera frames.
	Detected markers are stored in a deque and can be drawn on the video stream.

	Attributes:
		camObject: Parent Camera object
		idName (str): ArUco dictionary name (e.g., 'DICT_APRILTAG_36h11')
		res_rows (int): Height for marker detection
		res_cols (int): Width for marker detection
		fps_target (float): Target detection framerate in Hz
		calcRotations (bool): Whether to calculate marker rotations
		postFunction (callable): Callback function after each detection
		postFunctionArgs (dict): Arguments for postFunction
		config (dict): Drawing configuration (colors, line thickness, etc.)
		ids_of_interest (list): List of specific marker IDs to track (None for all)
		deque (deque): Most recent detection results {'ids', 'corners', 'centers',
			'rotations', 'frame_meta'} (frame_meta: see getFrameAndMeta()).

	Methods:
		start(): Start the detection thread
		stop(): Stop the detection thread and cleanup
	"""
	def __init__(self, camObject, idName, res_rows, res_cols, fps_target, calcRotations, postFunction, postFunctionArgs, configDict, ids_of_interest, decorate=True):
		self.camObject = camObject  # This is the parent!

		self.idName   = idName
		self.decorate = decorate
		self.decorationID = None

		self.res_rows = res_rows
		self.res_cols = res_cols
		self.resolution = f'{res_cols}x{res_rows}'

		self.fps_target  = fps_target		# Hz
		self.threadSleep = 1/fps_target		# seconds

		self.calcRotations = calcRotations

		self.postFunctionArgs = postFunctionArgs
		self.postFunctionArgs['idName'] = idName
		if (postFunction is None):
			self.postFunction = olab_utils._passFunction
		else:
			self.postFunction = postFunction

		self.config = configDict
		# self.color = color

		self.ids_of_interest = ids_of_interest

		self.fps = _make_fps_dict(recheckInterval=5)

		self.deque = deque(maxlen=1)
		self.deque.append({'ids': None, 'corners': [], 'centers': [], 'rotations': [], 'frame_meta': None})

		(self.cv2dict, self.cv2params) = olab_utils._resolveArucoDictAndParams(
			olab_utils.ARUCO_DICT[idName]['dict'])
		self.arucoDetector = cv2.aruco.ArucoDetector(self.cv2dict, self.cv2params)

		self.isThreadActive = False


	def _decorate(self, img, **kwargs):
		olab_utils.arucoDrawDetections(img, self.deque[0]['corners'],
									        self.deque[0]['ids'],
									        self.deque[0]['centers'],
									        self.deque[0]['rotations'], self.config)

	def _thread_Aruco(self):
		'''
		THIS IS A THREAD
		rate is in [Hz] (frames/second)
		self.camObject is the parent (from Camera).
		We are in self.camObject.aruco[idName]
		'''

		while self.camObject.camOn:
			try:
				timeNow = time.time()

				# FIXME -- It would be nice to cut out the `if` statements...

				# Throttle things if we're going faster than capture speed
				if (self.fps.actual >= self.camObject.fps['capture'].actual):
					with self.camObject.condition:
						self.camObject.condition.wait(1)   # added a timeout, just to keep from getting permanently stuck here

				# FIXME -- Why are we calculating this each time (in loop)?
				# We should only set resOption when properties change.
				img_x_y  = (self.res_cols, self.res_rows)
				orig_x_y = (self.camObject.res_cols, self.camObject.res_rows)
				if (img_x_y == orig_x_y):
					resOption = None
				else:
					resOption = img_x_y

				(img, frameMeta) = self.camObject.getFrameCopyAndMeta(colorOption='gray', resOption=resOption)

				# `corners` will be of same scale as original (captured) image
				(corners, ids, rejected, centers, rotations) = olab_utils.arucoDetectMarkers(img,
																		 self.cv2dict,
																		 self.cv2params,
																		 img_x_y  = img_x_y,
																		 orig_x_y = orig_x_y,
																		 detector = self.arucoDetector)

				'''
				centers = []
				rotations = []
				for i in range(0, len(corners)):
					# Find midpoint, using corner points 1 (NE) and 3 (SW)
					# NOTE:  These are not int coordinates.
					mp = ((corners[i][0][3][0] + corners[i][0][1][0])/2,
						  (corners[i][0][3][1] + corners[i][0][1][1])/2)
					centers.append(mp)
					if (self.calcRotations):
						# point 0 is top left, 3 is bottom left.  x increases to right, y increases down
						x = corners[i][0][0][0] - corners[i][0][3][0]
						y = corners[i][0][0][1] - corners[i][0][3][1]
						theta = math.atan2(x, -y)  # NOTE:  This is in [radians]

						rotations.append(theta)
						print(np.rad2deg(theta))
				'''
				'''
				if (len(corners) > 0):
					print(corners, centers, rotations)
				'''

				# Add detection info to deque:
				# print(len(self.deque))
				if (self.ids_of_interest is None):
					self.deque.append({'ids': ids, 'corners': corners, 'centers': centers, 'rotations': rotations, 'frame_meta': frameMeta})
				else:
					indices = olab_utils.arucoFindTagIndicesList(ids, self.ids_of_interest)
					if (len(indices)):
						self.deque.append({'ids': ids[indices], 'corners': corners[indices], 'centers': centers[indices], 'rotations': rotations[indices], 'frame_meta': frameMeta})
					else:
						self.deque.append({'ids': [], 'corners': [], 'centers': [], 'rotations': [], 'frame_meta': frameMeta})


					'''
					# self.camObject.logger.log(f'{ids=}, {corners=}, {type(ids)}, {type(corners)}', severity=olab_utils.SEVERITY_DEBUG)
					if (ids is None):
						self.deque.append({'ids': [], 'corners': [], 'centers': [], 'rotations': []})
					else:
						indices = [i for i in range(len(ids)) if ids[i] in self.ids_of_interest]
						if (len(indices) > 0):
							self.deque.append({'ids': [ids[i] for i in indices], 'corners': [corners[i] for i in indices], 'centers': [centers[i] for i in indices], 'rotations': [rotations[i] for i in indices]})

						else:
							self.deque.append({'ids': [], 'corners': [], 'centers': [], 'rotations': []})
					'''

				# Do some post-processing:
				self.postFunction(self.postFunctionArgs)

				self.camObject.calcFramerate(self.fps, 'aruco')

				self.camObject.reachback_pubCamStatus()
			except Exception as e:
				self.stop()
				self.camObject.logger.log(f'Error in Aruco {self.idName} thread: {e}', severity=olab_utils.SEVERITY_ERROR)
				break

			if (not self.isThreadActive):
				self.stop()
				self.camObject.logger.log(f'Stopping ArUco {self.idName} thread - no longer active.', severity=olab_utils.SEVERITY_INFO)
				break

			# Simplified version of rospy.sleep
			delta = max(0, timeNow + self.threadSleep - time.time())
			if (delta > 0):
				time.sleep(delta)

		# If while loop stops, shut down aruco:
		self.stop()


	def start(self):
		try:
			self.camObject.logger.log(f'Starting ArUco {self.idName} thread at {self.fps_target} fps', severity=olab_utils.SEVERITY_INFO)

			arucoThread = threading.Thread(target=self._thread_Aruco, args=())
			arucoThread.daemon = True    # Allows your main script to exit, shutting down this thread, too.
			# Set before the thread runs so add*() duplicate guards see it immediately,
			# and so a stop() issued before the thread's first line is not overwritten.
			self.isThreadActive = True
			arucoThread.start()

			# Add to decorations deque
			if (self.decorate):
				self.decorationID = int(time.time()*1000)
				self.camObject.dec['dequeAdd'].append({'function': self._decorate, 'idName': self.idName, 'decorationID': self.decorationID})

		except Exception as e:
			self.camObject.logger.log(f'Error in aruco start: {e}.', severity=olab_utils.SEVERITY_ERROR)
			# Don't leave a stuck-active flag or a stray overlay from a failed start().
			self.isThreadActive = False
			self.stop()

	def stop(self):
		try:
			if (self.idName in self.camObject.aruco):
				'''
				# Remove idName from self.camObject.decorations['aruco']
				if (self.idName in self.camObject.decorations['aruco']):
					self.camObject.decorations['aruco'].remove(self.idName)
				'''
				self.camObject.dec['dequeRemove'].append(self.decorationID)

				self.camObject.logger.log(f'Stopping ArUco {self.idName} thread.', severity=olab_utils.SEVERITY_INFO)

				self.isThreadActive = False
				self.deque.clear()
			else:
				self.camObject.logger.log(f'In stop, aruco {self.idName} dictionary is not defined', severity=olab_utils.SEVERITY_ERROR)
		except Exception as e:
			self.camObject.logger.log(f'Error in aruco stop: {e}.', severity=olab_utils.SEVERITY_ERROR)

	def edit(self, res_rows=None, res_cols=None, fps_target=5, postFunction=None, color=None):
		# Note:  `color=None` now implies "do not change color".
		try:
			# change fps_target, resolution, (function?)
			if ((res_rows is not None) and (res_cols is not None)):
				if ((res_cols, res_rows) != (self.res_cols, self.res_rows)):
					(self.res_cols, self.res_rows) = (int(res_cols), int(res_rows))
					self.resolution = f'{res_cols}x{res_rows}'

			if (fps_target != self.fps_target):
				self.fps_target = int(fps_target)
				self.threadSleep = 1/self.fps_target

			if (postFunction is not None):
				self.postFunction = postFunction

			if (color is not None):
				self.color = color
		except Exception as e:
			self.camObject.logger.log(f'Error in aruco edit: {e}.', severity=olab_utils.SEVERITY_ERROR)

class _Calibrate():
	"""Internal camera calibration feature class using checkerboard pattern detection.

	This class performs camera calibration by detecting checkerboard patterns in captured
	frames and computing the camera's intrinsic matrix and distortion coefficients.
	Run end conditions, callback arguments and outlier/coverage rules: see the
	Calibration section of docs/usage_guide.md.

	Attributes:
		camObject: Parent Camera instance managing this calibration feature.
		idName (str): Unique identifier for this calibration instance.
		res_rows (int): Target vertical resolution in pixels.
		res_cols (int): Target horizontal resolution in pixels.
		numImages (int): Number of checkerboard detections required for calibration.
		timeoutSec (float): Seconds without a new accepted board image before 'timeout'.
		pattern_size (tuple): Checkerboard dimensions as (cols, rows) of internal corners.
		square_size (float): Physical size of checkerboard squares in world units.
		postFunction (callable): Callback function invoked after calibration completes.
		progressFunction (callable): Optional callback invoked at start and after each capture attempt.
		deque (collections.deque): Thread-safe storage for latest detection results.
		isThreadActive (bool): Flag indicating if calibration thread is running.

	Key Methods:
		start(): Initiates calibration thread and begins collecting checkerboard images.
		stop(): Terminates calibration thread and cleans up resources.
	"""
	def __init__(self, camObject, idName, res_rows, res_cols, secBetweenImages, numImages, timeoutSec, pattern_size, square_size, postFunction, progressFunction=None, charuco=None):
		"""Initialize camera calibration feature.

		Args:
			camObject: Parent Camera instance.
			idName (str): Unique identifier for this calibration.
			res_rows (int): Target vertical resolution in pixels.
			res_cols (int): Target horizontal resolution in pixels.
			secBetweenImages (float): Time in seconds between image captures.
			numImages (int): Number of valid checkerboard detections needed.
			timeoutSec (float): Seconds without a new accepted board image before 'timeout'.
			pattern_size (tuple): Checkerboard dimensions (cols, rows) of internal corners.
			square_size (float): Physical size of squares in world units.
			postFunction (callable): Callback executed after calibration with results.
			progressFunction (callable, optional): Callback executed on the calibration
				thread at start and after each capture attempt.
			charuco (dict, optional): ChArUco board definition -- keys `squares`,
				`square_length`, `marker_length`, `dictionary`, `legacy_pattern` (see
				charuco._charucoBoard). None means a checkerboard (`pattern_size`,
				`square_size`). A ChArUco frame counts as accepted with 6+ corners spanning
				more than one board row and column.
		"""
		try:
			self.camObject = camObject  # This is the parent!

			self.idName   = idName
			self.decorationID = None

			self.res_rows = res_rows
			self.res_cols = res_cols
			self.resolution = f'{res_cols}x{res_rows}'

			# self.fps_target  = fps_target		# Hz
			# self.threadSleep = 1/fps_target		# seconds
			# self.fps = _make_fps_dict(recheckInterval=5)
			self.threadSleep = secBetweenImages		# seconds


			self.numImages    = numImages
			self.timeoutSec   = timeoutSec
			self.pattern_size = pattern_size
			self.square_size  = square_size
			self.charuco      = charuco

			if (postFunction is None):
				self.postFunction = olab_utils._passFunction
			else:
				self.postFunction = postFunction
			# Which 0.2.0 kwargs the callback accepts, checked once (None = all).
			self._postFunctionKwargNames = _callbackKwargNames(self.postFunction)

			self.progressFunction = progressFunction
			if (progressFunction is not None):
				self._progressFunctionKwargNames = _callbackKwargNames(progressFunction)

			# Set by stop(); also wakes the thread from its wait between images.
			self._stopEvent = threading.Event()
			# Once the thread fixes how the run ends, _requestStop() refuses.
			self._outcomeLock  = threading.Lock()
			self._outcomeFixed = False

			self.deque = deque(maxlen=1)
			self.deque.append({'checkerboard': None, 'corners': None, 'count': 0, 'img_x_y': (), 'orig_x_y': ()})

			self.isThreadActive = False
		except Exception as e:
			self.camObject.logger.log(f'Error in calibrate init: {e}.', severity=olab_utils.SEVERITY_ERROR)

	def _decorate(self, img, **kwargs):
		d = self.deque[0]
		if ('charuco_ids' in d):
			olab_utils.decorateCharucoCalibrate(img, d['marker_corners'], d['marker_ids'],
												d['charuco_corners'], d['charuco_ids'],
												d['count'], d['img_x_y'], d['orig_x_y'], addText=True)
			return
		olab_utils.decorateCalibrate(img,
									 self.deque[0]['checkerboard'],
									 self.deque[0]['corners'],
									 self.deque[0]['count'],
									 self.deque[0]['img_x_y'],
									 self.deque[0]['orig_x_y'], addText=True)

	def _reportProgress(self, count, boardFound, timeLastAccepted):
		"""Call progressFunction (on this thread) with the kwargs it accepts; never raises."""
		if (self.progressFunction is None):
			return
		kwargs = {'count': count, 'num_images': self.numImages, 'board_found': boardFound,
				  'seconds_until_timeout': max(0, self.timeoutSec - (time.monotonic() - timeLastAccepted)),
				  'state': 'running'}
		accepted = self._progressFunctionKwargNames		# None: the callback takes **kwargs
		try:
			self.progressFunction(**{k: v for (k, v) in kwargs.items() if (accepted is None) or (k in accepted)})
		except Exception as e:
			self.camObject.logger.log(f'Error in calibration {self.idName} progressFunction: {e}', severity=olab_utils.SEVERITY_ERROR)

	def _thread_Calibrate(self):
		# See https://github.com/opencv/opencv/blob/master/samples/python/calibrate.py
		# See https://learnopencv.com/camera-calibration-using-opencv/

		# Defining the dimensions of checkerboard
		CHECKERBOARD = self.pattern_size   # e.g., (6,9)

		# cornerSubPix() stopping rule: 30 iterations or a move under 0.001 px.
		criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

		# Create vector to store vectors of 3D points for each checkerboard image
		objpoints = []
		# Create vector to store vectors of 2D points for each checkerboard image
		imgpoints = []

		# Define the world coordinates for 3D points
		objp = np.zeros((1, CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
		objp[0,:,:2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
		objp *= self.square_size

		charucoDetector = None

		# The result, holding failure values until a run completes.
		out = {'success': False, 'mtx': [], 'dist': [], 'total_error': -1, 'mean_error': -1,
			   'rms': None, 'images_used': 0, 'coverage': None, 'reason': 'error'}
		sensorInfo = None

		img_x_y  = (self.res_cols, self.res_rows)
		orig_x_y = (self.camObject.res_cols, self.camObject.res_rows)
		if (img_x_y == orig_x_y):
			resOption = None
		else:
			resOption = img_x_y

		try:
			if (self.charuco is not None):
				charucoDetector = cv2.aruco.CharucoDetector(_charucoBoard(**self.charuco))

			# The sensor mode the images are collected in.
			sensorInfo = self.camObject.getSensorInfo()

			# timeoutSec counts from the last accepted board image (or from here).
			timeLastAccepted = time.monotonic()
			endReason = None
			self._reportProgress(0, False, timeLastAccepted)

			while self.isThreadActive:
				if (not self.camObject.camOn):
					endReason = 'camera_off'
					break

				# We should be going very slowly...no need to wait for next frame.
				timeNow = time.monotonic()

				gray = self.camObject.getFrameCopy(colorOption='gray', resOption=resOption)

				if (charucoDetector is not None):
					# Partial views are fine: each corner is identified by its markers.
					(chCorners, chIds, mkCorners, mkIds) = charucoDetector.detectBoard(gray)
					ret = (chIds is not None) and (len(chIds) >= _CHARUCO_MIN_CORNERS)
					if ret:
						# Corner ids run row-major over the (cols-1) x (rows-1) inner corners. Corners
						# in a single board row or column are collinear and make calibrateCamera fail.
						inner = self.charuco['squares'][0] - 1
						ids = np.asarray(chIds).ravel()
						ret = (len(set((ids // inner).tolist())) > 1) and (len(set((ids % inner).tolist())) > 1)
					if ret:
						(objPts, imgPts) = charucoDetector.getBoard().matchImagePoints(chCorners, chIds)
						objpoints.append(objPts)
						imgpoints.append(imgPts)
						timeLastAccepted = time.monotonic()
					self.deque.append({'charuco_corners': chCorners, 'charuco_ids': chIds,
									   'marker_corners': mkCorners, 'marker_ids': mkIds,
									   'count': len(imgpoints), 'img_x_y': img_x_y, 'orig_x_y': orig_x_y})
				else:
					# Find the chess board corners
					# If desired number of corners are found in the image then ret = true
					ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE)

					"""
					If desired number of corners are detected,
					refine the pixel coordinates and display
					them on the images of checker board
					"""
					if ret == True:
						objpoints.append(objp)
						# refining pixel coordinates for given 2d points.
						corners2 = cv2.cornerSubPix(gray, corners, (11,11),(-1,-1), criteria)

						imgpoints.append(corners2)

						# Add detection info to deque:
						self.deque.append({'checkerboard': CHECKERBOARD, 'corners': corners2, 'count': len(imgpoints), 'img_x_y': img_x_y, 'orig_x_y': orig_x_y})

						timeLastAccepted = time.monotonic()
					else:
						self.deque.append({'checkerboard': None, 'corners': None, 'count': len(imgpoints), 'img_x_y': img_x_y, 'orig_x_y': orig_x_y})

				self._reportProgress(len(imgpoints), bool(ret), timeLastAccepted)

				if (len(imgpoints) >= self.numImages):
					endReason = 'completed'
					break

				# Wait between images; stop() ends the wait early.
				delta = max(0, timeNow + self.threadSleep - time.monotonic())
				if (delta > 0):
					self._stopEvent.wait(delta)

				# Never assign camOn to isThreadActive: that would undo a stop() made during the sleep.
				if (not self.camObject.camOn):
					endReason = 'camera_off'
					break
				if (time.monotonic() - timeLastAccepted >= self.timeoutSec):
					endReason = 'timeout'
					break

			with self._outcomeLock:
				# A stop accepted before this point wins over 'completed'/'timeout'.
				if (self._stopEvent.is_set() and (endReason != 'camera_off')):
					endReason = None
				self._outcomeFixed = True

			if (endReason == 'completed'):
				result = _calibrateFromViews(objpoints, imgpoints, gray.shape[::-1])
				self.camObject.logger.log(f'Calibration {self.idName} at {self.resolution}: rms {result["rms"]:.3f} px, '
					f'{result["images_used"]}/{len(imgpoints)} images used, coverage {result["coverage"]}, '
					f'matrix {result["mtx"].tolist()}, dist {result["dist"].ravel().tolist()}', severity=olab_utils.SEVERITY_INFO)
				out.update({k: result[k] for k in ('mtx', 'dist', 'total_error', 'mean_error', 'rms', 'images_used', 'coverage')},
						   success=True, reason='completed')
			else:
				# No reason of its own means stop() ended the loop with the camera still on.
				out['reason'] = endReason or 'stopped'
				self.camObject.logger.log(f'Calibration {self.idName} ended without a result ({out["reason"]}) after {len(imgpoints)} of {self.numImages} images.', severity=olab_utils.SEVERITY_INFO)

		except Exception as e:
			self.camObject.logger.log(f'Error in calibration {self.idName} thread: {e}', severity=olab_utils.SEVERITY_ERROR)

		finally:
			with self._outcomeLock:
				self._outcomeFixed = True
			ok = out['success']
			sensor_model = sensorInfo.get('model') if sensorInfo else None
			sensor_mode  = sensorInfo.get('mode') if sensorInfo else None
			self.deque.append({'state': 'success' if ok else out['reason'], 'reason': out['reason'],
				'resolution': self.resolution, 'count': len(imgpoints),
				'rms': out['rms'], 'mean_error': out['mean_error'] if ok else None,
				'total_error': out['total_error'] if ok else None,
				'matrix': out['mtx'] if ok else None, 'dist': out['dist'] if ok else None,
				'images_used': out['images_used'], 'images_collected': len(imgpoints),
				'coverage': out['coverage'], 'sensor_model': sensor_model, 'sensor_mode': sensor_mode})
			self.stop()

			kwargs = {'success': ok, 'res': f'{self.res_cols}x{self.res_rows}', 'mtx': out['mtx'], 'dist': out['dist'],
					  'total_error': out['total_error'], 'mean_error': out['mean_error']}
			newKwargs = {'rms': out['rms'], 'images_used': out['images_used'], 'images_collected': len(imgpoints),
						 'coverage': out['coverage'], 'sensor_model': sensor_model, 'sensor_mode': sensor_mode,
						 'reason': out['reason']}
			accepted = self._postFunctionKwargNames		# None: the callback takes **kwargs
			kwargs.update({k: v for (k, v) in newKwargs.items() if (accepted is None) or (k in accepted)})
			try:
				self.postFunction(**kwargs)
			except Exception as e:
				self.camObject.logger.log(f'Error in calibration {self.idName} postFunction: {e}', severity=olab_utils.SEVERITY_ERROR)


	def start(self):
		"""Start calibration thread to collect checkerboard images.

		Launches a daemon thread that captures images at regular intervals, detects
		checkerboard patterns, and computes calibration parameters.
		Automatically registers a decoration function to visualize detected corners.

		Returns:
			bool: True if the thread was launched, False if starting it failed.
		"""
		try:
			'''
			# Add idName to self.decorations['calibrate']
			if (self.idName not in self.camObject.decorations['calibrate']):
				self.camObject.decorations['calibrate'].append(self.idName)
			'''
			# Add to decorations deque
			# FIXME -- Maybe we don't necessarily want to decorate?
			self.decorationID = int(time.time()*1000)
			self.camObject.dec['dequeAdd'].append({'function': self._decorate, 'idName': self.idName, 'decorationID': self.decorationID})

			self.camObject.logger.log(f'Starting calibration {self.idName} thread at {self.threadSleep} sec betw images', severity=olab_utils.SEVERITY_INFO)

			calThread = threading.Thread(target=self._thread_Calibrate, args=())
			calThread.daemon = True    # Allows your main script to exit, shutting down this thread, too.
			# Set before the thread runs so add*() duplicate guards see it immediately,
			# and so a stop() issued before the thread's first line is not overwritten.
			self.isThreadActive = True
			calThread.start()
			return True
		except Exception as e:
			self.camObject.logger.log(f'Error in calibrate start: {e}.', severity=olab_utils.SEVERITY_ERROR)
			# Don't leave a stuck-active flag or a stray overlay from a failed start().
			self.isThreadActive = False
			self.stop()
			return False

	def _requestStop(self):
		"""stop() if the run is active and its ending not yet fixed; True if it was."""
		with self._outcomeLock:
			if ((not self.isThreadActive) or self._outcomeFixed):
				return False
			self.stop()
			return True

	def stop(self):
		"""Stop calibration thread and clean up resources.

		Signals the calibration thread to terminate, removes associated decorations,
		and clears the detection deque. Safe to call even if calibration has already
		completed or was never started.
		"""
		try:
			if (self.idName in self.camObject.calibrate):
				'''
				# Remove idName from self.camObject.decorations['calibrate']
				if (self.idName in self.camObject.decorations['calibrate']):
					self.camObject.decorations['calibrate'].remove(self.idName)
				'''
				self.camObject.dec['dequeRemove'].append(self.decorationID)

				self.camObject.logger.log(f'Stopping calibrate {self.idName} thread.', severity=olab_utils.SEVERITY_INFO)

				self.isThreadActive = False
				self._stopEvent.set()
				# Retain a terminal calibration result for callers/UI status.  Ordinary
				# in-progress samples are still discarded when the user stops early.
				if not (self.deque and isinstance(self.deque[-1], dict) and self.deque[-1].get('state') in _CALIB_TERMINAL_STATES):
					self.deque.clear()
			else:
				self.camObject.logger.log(f'In stop, calibrate {self.idName} name is not defined', severity=olab_utils.SEVERITY_ERROR)
		except Exception as e:
			self.camObject.logger.log(f'Error in calibrate stop: {e}.', severity=olab_utils.SEVERITY_ERROR)


class _Barcode():
	"""Internal barcode detection feature class using pyzbar library.

	This class detects and decodes 1D and 2D barcodes (including QR codes) in camera
	frames using the pyzbar library. Detection runs continuously in a separate thread
	at a specified frame rate, with results stored in a thread-safe deque.

	Attributes:
		camObject: Parent Camera instance managing this barcode detector.
		idName (str): Unique identifier for this barcode detection instance.
		res_rows (int): Target vertical resolution in pixels.
		res_cols (int): Target horizontal resolution in pixels.
		fps_target (float): Target detection rate in frames per second.
		postFunction (callable): Callback function invoked after each detection cycle.
		postFunctionArgs (dict): Arguments passed to the post-processing callback.
		color (tuple): RGB color for visualization of detected barcodes.
		deque (collections.deque): Thread-safe storage for latest detection results.
		fps (dict): Frame rate tracking metrics for this detector.
		isThreadActive (bool): Flag indicating if detection thread is running.

	Key Methods:
		start(): Launches barcode detection thread.
		stop(): Terminates detection thread and cleans up resources.
	"""
	def __init__(self, camObject, idName, res_rows, res_cols, fps_target, postFunction, postFunctionArgs, color, decorate=True):
		"""Initialize barcode detection feature.

		Args:
			camObject: Parent Camera instance.
			idName (str): Unique identifier for this barcode detector.
			res_rows (int): Target vertical resolution in pixels.
			res_cols (int): Target horizontal resolution in pixels.
			fps_target (float): Target detection rate in Hz.
			postFunction (callable): Callback executed after each detection cycle.
			postFunctionArgs (dict): Arguments for post-processing callback.
			color (tuple): RGB color tuple for barcode visualization.
			decorate (bool): Whether to register this feature's detection overlay on the
				streamed frame. Default True.
		"""
		try:
			# https://pypi.org/project/pyzbar/
			from pyzbar import pyzbar
			self.pyzbar = pyzbar

			self.camObject = camObject  # This is the parent!

			self.idName   = idName
			self.decorate = decorate
			self.decorationID = None

			self.res_rows = res_rows
			self.res_cols = res_cols
			self.resolution = f'{res_cols}x{res_rows}'

			self.fps_target  = fps_target		# Hz
			self.threadSleep = 1/fps_target		# seconds

			self.postFunctionArgs = postFunctionArgs
			self.postFunctionArgs['idName'] = idName
			if (postFunction is None):
				self.postFunction = olab_utils._passFunction
			else:
				self.postFunction = postFunction

			self.color = color

			self.fps = _make_fps_dict(recheckInterval=5)

			self.deque = deque(maxlen=1)
			self.deque.append({'data': [], 'codeTypes': [], 'qualities': [], 'corners': [], 'color': self.color})

			self.isThreadActive = False

		except Exception as e:
			self.camObject.logger.log(f'Error in barcode init: {e}.', severity=olab_utils.SEVERITY_ERROR)


	def _decorate(self, img, **kwargs):
		# print('idName:', idName, 'barcode[idName]:', self.barcode[idName].deque[0])
		# print(self.barcode[idName].deque[0])
		olab_utils.decorateBarcode(img,
								   self.deque[0]['corners'],
								   self.deque[0]['data'],
								   self.deque[0]['color'], addText=True)


	def _thread_Barcode(self):

		'''
		THIS IS A THREAD
		rate is in [Hz] (frames/second)
		self.camObject is the parent (from Camera).
		We are in self.camObject.barcode['default]
		'''

		while self.camObject.camOn:
			try:
				timeNow = time.time()

				# FIXME -- It would be nice to cut out the `if` statements...

				# Throttle things if we're going faster than capture speed
				if (self.fps.actual >= self.camObject.fps['capture'].actual):
					with self.camObject.condition:
						self.camObject.condition.wait(1)   # added a timeout, just to keep from getting permanently stuck here

				'''
				# FIXME -- This was copied from ROI.  Is barcode as brittle?
				# This won't work if cam resolution has changed.
				if ((self.res_cols, self.res_rows) != (self.camObject.res_cols, self.camObject.res_rows)):
					raise Exception('Resolution changed. Stopping Barcode thread')
					# self.stop()
					# break
				'''

				data      = []
				codeTypes = []
				qualities = []
				corners   = []

				codeList = self.pyzbar.decode(self.camObject.getFrameCopy())	   # Don't need a copy?
				for detections in codeList:
					data.append(str(detections.data, 'utf-8'))
					codeTypes.append(detections.type)
					qualities.append(detections.quality)
					'''
					This was giving really inconsistent results.
					We'll just use the rectangle instead.
					poly = []
					for vertex in detections.polygon:
						poly.append([vertex.x, vertex.y])
					corners.append(np.array(poly, np.int32).reshape((-1, 1, 2)))
					'''
					rect = [(int(detections.rect.left), int(detections.rect.top)),
							(int(detections.rect.left+detections.rect.width), int(detections.rect.top+detections.rect.height))]
					corners.append(rect)

				# Add detection info to deque:
				self.deque.append({'data': data, 'codeTypes': codeTypes, 'qualities': qualities, 'corners': corners, 'color': self.color})

				# Do some post-processing:
				self.postFunction(self.postFunctionArgs)

				self.camObject.calcFramerate(self.fps, 'barcode')

				self.camObject.reachback_pubCamStatus()
			except Exception as e:
				self.stop()
				self.camObject.logger.log(f'Error in barcode {self.idName} thread: {e}', severity=olab_utils.SEVERITY_ERROR)
				break

			if (not self.isThreadActive):
				self.stop()
				self.camObject.logger.log(f'Stopping barcode {self.idName} thread.', severity=olab_utils.SEVERITY_INFO)
				break

			# Simplified version of rospy.sleep
			delta = max(0, timeNow + self.threadSleep - time.time())
			if (delta > 0):
				time.sleep(delta)

		# If while loop stops, shut down barcode:
		self.stop()


	def start(self):
		"""Start barcode detection thread at the configured frame rate.

		Launches a daemon thread that continuously captures frames, decodes barcodes,
		and stores detection results. The thread automatically throttles itself to
		match the camera's capture rate. Registers a decoration function to visualize
		detected barcodes on the video stream.
		"""
		try:
			'''
			# Add idName to self.decorations['barcode']
			if (self.idName not in self.camObject.decorations['barcode']):
				self.camObject.decorations['barcode'].append(self.idName)
			'''
			# Add to decorations deque
			if (self.decorate):
				self.decorationID = int(time.time()*1000)
				self.camObject.dec['dequeAdd'].append({'function': self._decorate, 'idName': self.idName, 'decorationID': self.decorationID})

			self.camObject.logger.log(f'Starting barcode {self.idName} thread at {self.fps_target} fps', severity=olab_utils.SEVERITY_INFO)

			barThread = threading.Thread(target=self._thread_Barcode, args=())
			barThread.daemon = True    # Allows your main script to exit, shutting down this thread, too.
			# Set before the thread runs so add*() duplicate guards see it immediately,
			# and so a stop() issued before the thread's first line is not overwritten.
			self.isThreadActive = True
			barThread.start()

		except Exception as e:
			self.camObject.logger.log(f'Error in barcode start: {e}.', severity=olab_utils.SEVERITY_ERROR)
			# Don't leave a stuck-active flag or a stray overlay from a failed start().
			self.isThreadActive = False
			self.stop()


	def stop(self):
		"""Stop barcode detection thread and clean up resources.

		Signals the detection thread to terminate, removes associated decorations,
		and clears the detection deque. Safe to call multiple times.
		"""
		try:
			if (self.idName in self.camObject.barcode):
				'''
				# Remove idName from self.camObject.decorations['barcode']
				if (self.idName in self.camObject.decorations['barcode']):
					self.camObject.decorations['barcode'].remove(self.idName)
				'''
				self.camObject.dec['dequeRemove'].append(self.decorationID)

				self.camObject.logger.log(f'Stopping barcode {self.idName} thread.', severity=olab_utils.SEVERITY_INFO)

				self.isThreadActive = False
				self.deque.clear()

			else:
				self.camObject.logger.log(f'In stop, barcode {self.idName} name is not defined', severity=olab_utils.SEVERITY_ERROR)
		except Exception as e:
			self.camObject.logger.log(f'Error in barcode stop: {e}.', severity=olab_utils.SEVERITY_ERROR)


	def edit(self, fps_target=None, res_rows=None, res_cols=None):
		self.camObject.logger.log('Sorry, barcode editing is not supported.', severity=olab_utils.SEVERITY_WARNING)


class _QRCode():
	"""Internal QR-code detection feature class, using a selectable decoder.

	Unlike `_Barcode` (generic pyzbar-based 1D/2D scanning), this class decodes only
	QR codes and lets you pick the decoder. Like `_Aruco` and `_Barcode`, it reports
	raw detections only (payload data + corners) -- it does NOT compute distance or
	pose itself. To get distance/pose, call olab_utils.findTagPose() (and, for a
	world-frame position, olab_utils.findTagPoseGlobal()/findCameraPoseGlobal())
	from your own postFunction with your own known tag size, exactly the way ArUco
	pose is computed in docs/usage_guide.md -- these work for any single planar
	tag's 4 corners, ArUco or QR.

	Corner order matters if you compute pose from `corners` yourself: it must be
	anchored to the QR symbol's own frame, not to image-space geometry, or recovered
	yaw will jump by multiples of 90 degrees depending on viewing angle instead of
	tracking the physical tag.

	- decoder='cv2' (default): cv2.QRCodeDetector's corner order is derived from the
	  QR's finder patterns and is symbol-frame-anchored (empirically verified: rotating
	  the physical tag rotates the *labeling* of the returned corners in lockstep, not
	  their image-relative position). Safe to use for pose.
	- decoder='pyzbar': its polygon corner order is NOT reliably symbol-frame-anchored
	  (empirically inconsistent under physical rotation). Corners are still returned
	  (and are fine for drawing/decoration, or for a "is a tag present" check), but if
	  you compute pose from them, only distance/position are meaningful -- orientation
	  will not reliably track the physical tag. Prefer decoder='cv2' when you need pose.

	Attributes:
		camObject: Parent Camera instance managing this QR detector.
		idName (str): Unique identifier for this QR detection instance.
		decoder (str): 'cv2' or 'pyzbar'.
		ids_of_interest (list or None): If given, only these decoded payloads are
			reported at all; None reports every decoded payload.
		deque (collections.deque): Thread-safe storage for latest detection results --
			{'data', 'corners', 'color'}, with 'data'/'corners' parallel lists.

	Key Methods:
		start(): Launches QR detection thread.
		stop(): Terminates detection thread and cleans up resources.
	"""
	_STORE = 'qr'				# name of the Camera dict holding instances of this class
	_LABEL = 'QRCode'			# used in log messages

	def __init__(self, camObject, idName, decoder, ids_of_interest,
				 res_rows, res_cols, fps_target, postFunction, postFunctionArgs, color, decorate=True):
		# Set first, unconditionally, so that even if construction fails
		# partway through (e.g. an invalid decoder, below), this object is
		# never left without the attribute addQR() checks on a later retry --
		# a caller can just call addQR() again with a corrected decoder.
		self.isThreadActive = False

		try:
			self.camObject = camObject  # This is the parent!

			self.idName = idName
			self.decorate = decorate
			self.decorationID = None

			self.decoder = decoder
			self._setupDecoder(decoder)

			self.ids_of_interest = ids_of_interest

			self.res_rows = res_rows
			self.res_cols = res_cols
			self.resolution = f'{res_cols}x{res_rows}'

			self.fps_target  = fps_target		# Hz
			self.threadSleep = 1/fps_target		# seconds

			# Copy (rather than mutate in place) so that a caller-supplied
			# dict is never modified out from under them, and so that two
			# QR instances started with the same default (None/{}) never end
			# up sharing -- and clobbering -- the same 'idName' entry.
			self.postFunctionArgs = dict(postFunctionArgs) if postFunctionArgs else {}
			self.postFunctionArgs['idName'] = idName
			if (postFunction is None):
				self.postFunction = olab_utils._passFunction
			else:
				self.postFunction = postFunction

			self.color = color

			self.fps = _make_fps_dict(recheckInterval=5)

			self.deque = deque(maxlen=1)
			self.deque.append({'data': [], 'corners': [], 'color': self.color})

		except Exception as e:
			self.camObject.logger.log(f'Error in {self._LABEL} init: {e}.', severity=olab_utils.SEVERITY_ERROR)


	def _setupDecoder(self, decoder):
		if (decoder == 'cv2'):
			self._qrDetector = cv2.QRCodeDetector()
		elif (decoder == 'pyzbar'):
			# https://pypi.org/project/pyzbar/
			from pyzbar import pyzbar
			self.pyzbar = pyzbar
		else:
			raise ValueError(f"Unknown QR decoder '{decoder}'; expected 'cv2' or 'pyzbar'")


	def _decode(self, img):
		'''Returns a list of (payload, corners_4x2) tuples.'''
		if (self.decoder == 'cv2'):
			return self._decodeCv2(img)
		return self._decodePyzbar(img)


	def _decorate(self, img, **kwargs):
		olab_utils.decorateQR(img, self.deque[0]['corners'], self.deque[0]['data'],
							   self.deque[0]['color'], addText=True)


	def _decodeCv2(self, img):
		'''Returns a list of (payload, corners_4x2) tuples.'''
		detections = []
		ret, decoded_info, points, _ = self._qrDetector.detectAndDecodeMulti(img)
		if ret and (points is not None):
			for i, data in enumerate(decoded_info):
				if not data:
					continue   # located but not decoded -- nothing to report
				corners = np.asarray(points[i], dtype=np.float64).reshape(4, 2)
				detections.append((data, corners))
		return detections


	def _decodePyzbar(self, img):
		'''Returns a list of (payload, corners_4x2) tuples.'''
		detections = []
		codeList = self.pyzbar.decode(img, symbols=[self.pyzbar.ZBarSymbol.QRCODE])
		for d in codeList:
			data = d.data.decode('utf-8')
			poly = d.polygon
			if (len(poly) == 4):
				corners = np.array([[p.x, p.y] for p in poly], dtype=np.float64)
			else:
				# Not a clean quadrilateral -- fall back to the axis-aligned rect.
				corners = np.array([
					[d.rect.left,                  d.rect.top],
					[d.rect.left + d.rect.width,   d.rect.top],
					[d.rect.left + d.rect.width,   d.rect.top + d.rect.height],
					[d.rect.left,                  d.rect.top + d.rect.height],
				], dtype=np.float64)
			detections.append((data, corners))
		return detections


	@staticmethod
	def _scaleCorners(corners, img_x_y, orig_x_y):
		'''
		Scale corner coordinates from the (possibly downscaled) processing
		resolution back to the original capture resolution -- same approach
		as olab_utils.arucoDetectMarkers()'s xscale/yscale, so `corners` is
		always reported in the original capture frame's coordinate system
		regardless of res_rows/res_cols.
		'''
		xscale = orig_x_y[0] / img_x_y[0]
		yscale = orig_x_y[1] / img_x_y[1]
		scaled = corners.copy()
		scaled[:, 0] *= xscale
		scaled[:, 1] *= yscale
		return scaled


	def _thread_QRCode(self):
		'''
		THIS IS A THREAD
		rate is in [Hz] (frames/second)
		self.camObject is the parent (from Camera).
		We are in self.camObject.qr[idName]
		'''

		while self.camObject.camOn:
			try:
				timeNow = time.time()

				# Throttle things if we're going faster than capture speed
				if (self.fps.actual >= self.camObject.fps['capture'].actual):
					with self.camObject.condition:
						self.camObject.condition.wait(1)   # added a timeout, just to keep from getting permanently stuck here

				# `corners` (below) will be scaled back to this original size.
				img_x_y  = (self.res_cols, self.res_rows)
				orig_x_y = (self.camObject.res_cols, self.camObject.res_rows)
				if (img_x_y == orig_x_y):
					resOption = None
				else:
					resOption = img_x_y

				img = self.camObject.getFrameCopy(resOption=resOption)

				rawDetections = self._decode(img)

				data, corners = [], []
				for (payload, cornerArr) in rawDetections:
					if (self.ids_of_interest is not None) and (payload not in self.ids_of_interest):
						continue
					if (img_x_y != orig_x_y):
						cornerArr = self._scaleCorners(cornerArr, img_x_y, orig_x_y)
					data.append(payload)
					corners.append(cornerArr)

				# Add detection info to deque:
				self.deque.append({'data': data, 'corners': corners, 'color': self.color})

				# Do some post-processing:
				self.postFunction(self.postFunctionArgs)

				self.camObject.calcFramerate(self.fps, 'qr')

				self.camObject.reachback_pubCamStatus()
			except Exception as e:
				self.stop()
				self.camObject.logger.log(f'Error in {self._LABEL} {self.idName} thread: {e}', severity=olab_utils.SEVERITY_ERROR)
				break

			if (not self.isThreadActive):
				self.stop()
				self.camObject.logger.log(f'Stopping {self._LABEL} {self.idName} thread.', severity=olab_utils.SEVERITY_INFO)
				break

			# Simplified version of rospy.sleep
			delta = max(0, timeNow + self.threadSleep - time.time())
			if (delta > 0):
				time.sleep(delta)

		# If while loop stops, shut down QR code detection:
		self.stop()


	def start(self):
		"""Start QR-code detection thread at the configured frame rate.

		Launches a daemon thread that continuously captures frames, decodes QR codes,
		and stores detection results (payload data + corners). The thread automatically
		throttles itself to match the camera's capture rate. Registers a decoration
		function to visualize detected QR codes on the video stream.
		"""
		try:
			if (self.decorate):
				self.decorationID = int(time.time()*1000)
				self.camObject.dec['dequeAdd'].append({'function': self._decorate, 'idName': self.idName, 'decorationID': self.decorationID})

			self.camObject.logger.log(f'Starting {self._LABEL} {self.idName} thread at {self.fps_target} fps (decoder={self.decoder})', severity=olab_utils.SEVERITY_INFO)

			qrThread = threading.Thread(target=self._thread_QRCode, args=())
			qrThread.daemon = True    # Allows your main script to exit, shutting down this thread, too.
			# Set before the thread runs so add*() duplicate guards see it immediately,
			# and so a stop() issued before the thread's first line is not overwritten.
			self.isThreadActive = True
			qrThread.start()

		except Exception as e:
			self.camObject.logger.log(f'Error in {self._LABEL} start: {e}.', severity=olab_utils.SEVERITY_ERROR)
			# Don't leave a stuck-active flag or a stray overlay from a failed start().
			self.isThreadActive = False
			self.stop()


	def stop(self):
		"""Stop QR-code detection thread and clean up resources.

		Signals the detection thread to terminate, removes associated decorations,
		and clears the detection deque. Safe to call multiple times.
		"""
		try:
			if (self.idName in getattr(self.camObject, self._STORE)):
				self.camObject.dec['dequeRemove'].append(self.decorationID)

				self.camObject.logger.log(f'Stopping {self._LABEL} {self.idName} thread.', severity=olab_utils.SEVERITY_INFO)

				self.isThreadActive = False
				self.deque.clear()
			else:
				self.camObject.logger.log(f'In stop, {self._LABEL} {self.idName} name is not defined', severity=olab_utils.SEVERITY_ERROR)
		except Exception as e:
			self.camObject.logger.log(f'Error in {self._LABEL} stop: {e}.', severity=olab_utils.SEVERITY_ERROR)


	def edit(self, fps_target=None, res_rows=None, res_cols=None):
		self.camObject.logger.log(f'Sorry, {self._LABEL} editing is not supported.', severity=olab_utils.SEVERITY_WARNING)


class _DataMatrix(_QRCode):
	"""Internal Data Matrix detection feature class, decoding with zxing-cpp.

	Reuses every part of `_QRCode` (thread, fps throttling, scaling, ids_of_interest,
	decoration, stop) except the decoder: only Data Matrix symbols are decoded, by
	zxingcpp (the optional `datamatrix` extra, Python 3.11+). Results are stored in
	`Camera.datamatrix[idName]` as {'data', 'corners', 'color'}, same shape as `_QRCode`.

	Like `_QRCode`, it reports raw detections only. For pose, call
	olab_utils.findTagPose() from your own postFunction with the symbol's physical side
	length, exactly as for QR/ArUco.

	Corner order: zxing-cpp reports [top-left, top-right, bottom-right, bottom-left] of
	the SYMBOL'S OWN frame, whose bottom-left is the corner of the solid L-shaped finder
	pattern (the other two sides carry the alternating clock pattern). So the order
	rotates with the physical tag and is safe for orientation/yaw, as for cv2's QR corners.
	Verified on synthetic renders at six in-plane rotations (0, 37, 90, 180, 225, 270 degrees; tests/test_datamatrix.py); NOT yet
	verified on a real camera. The corners are the outer corners of the symbol's modules
	(the quiet zone is excluded), so the physical size to use for pose is the printed
	symbol's side, not the whole printed label.
	"""
	_STORE = 'datamatrix'
	_LABEL = 'DataMatrix'

	def _setupDecoder(self, decoder):
		import zxingcpp
		self._zxingcpp = zxingcpp

	def _decode(self, img):
		'''Returns a list of (payload, corners_4x2) tuples.'''
		zx = self._zxingcpp
		detections = []
		for barcode in zx.read_barcodes(img, formats=zx.BarcodeFormat.DataMatrix):
			p = barcode.position
			corners = np.array([[pt.x, pt.y] for pt in (p.top_left, p.top_right, p.bottom_right, p.bottom_left)], dtype=np.float64)
			detections.append((barcode.text, corners))
		return detections


class _FaceDetect():
	"""Internal face detection feature class using cv2.FaceDetectorYN (YuNet).

	This class detects human faces (plus 5 facial landmark points per face) in
	camera frames using OpenCV's built-in YuNet DNN model. Detection runs
	continuously in a separate thread at a specified frame rate, supporting
	both CPU and GPU inference.

	Attributes:
		camObject: Parent Camera instance managing this face detector.
		idName (str): Unique identifier for this face detection instance.
		res_rows (int): Target vertical resolution in pixels.
		res_cols (int): Target horizontal resolution in pixels.
		fps_target (float): Target detection rate in frames per second.
		postFunction (callable): Callback function invoked after each detection cycle.
		postFunctionArgs (dict): Arguments passed to the post-processing callback.
		color (tuple): RGB color for visualization of detected faces.
		conf_threshold (float): Minimum confidence threshold for face detections.
		model_name (str): YuNet ONNX model filename (e.g. "face_detection_yunet_2023mar.onnx").
		device (str): Computation device ("cpu" or "gpu").
		modelPath (str): Directory path containing DNN model files.
		faceDetector (cv2.FaceDetectorYN): Cached detector, built once at construction.
		deque (collections.deque): Thread-safe storage for latest detection results.
		fps (dict): Frame rate tracking metrics for this detector.
		isThreadActive (bool): Flag indicating if detection thread is running.

	Key Methods:
		start(): Launches face detection thread.
		stop(): Terminates detection thread and cleans up resources.
	"""
	def __init__(self, camObject, idName, res_rows, res_cols, fps_target, postFunction, postFunctionArgs, color, conf_threshold, model_name, device, modelPath, decorate=True, drawLandmarks=True):
		"""Initialize face detection feature.

		Args:
			camObject: Parent Camera instance.
			idName (str): Unique identifier for this face detector.
			res_rows (int): Target vertical resolution in pixels.
			res_cols (int): Target horizontal resolution in pixels.
			fps_target (float): Target detection rate in Hz.
			postFunction (callable): Callback executed after each detection cycle.
			postFunctionArgs (dict): Arguments for post-processing callback.
			color (tuple): RGB color tuple for face bounding box visualization.
			conf_threshold (float): Minimum confidence (0.0-1.0) for detections.
			model_name (str): YuNet ONNX model filename, resolved against modelPath
				(e.g. "face_detection_yunet_2023mar.onnx" (fp32, default) or
				"face_detection_yunet_2023mar_int8.onnx" (smaller/faster, lower accuracy)).
			device (str): Computation device ("cpu" or "gpu").
			modelPath (str): Path to directory containing model files, or None for default.
			decorate (bool): Whether to register this feature's detection overlay on the
				streamed frame. Default True.
			drawLandmarks (bool): Whether to draw the 5 facial landmark points (eyes,
				nose, mouth corners) on the streamed frame, in addition to the
				bounding box. Default True.

		Raises:
			Exception: any failure while resolving/loading the YuNet model (missing/
				corrupt file, unsupported OpenCV build, unavailable GPU device, etc)
				propagates directly -- deliberately not caught/logged-only here, so a
				broken construction can never leave a live entry in
				Camera.facedetect with no started thread. Camera.addFaceDetect()'s own
				try/except is the single place this surfaces as one actionable error.
		"""
		# https://docs.opencv.org/4.x/df/d20/classcv_1_1FaceDetectorYN.html
		# https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet

		self.camObject = camObject  # This is the parent!

		self.idName   = idName
		self.decorate = decorate
		self.drawLandmarks = drawLandmarks
		self.decorationID = None

		self.res_rows = res_rows
		self.res_cols = res_cols
		self.resolution = f'{res_cols}x{res_rows}'

		self.fps_target  = fps_target		# Hz
		self.threadSleep = 1/fps_target		# seconds

		self.postFunctionArgs = postFunctionArgs
		self.postFunctionArgs['idName'] = idName
		if (postFunction is None):
			self.postFunction = olab_utils._passFunction
		else:
			self.postFunction = postFunction

		if (modelPath):
			self.modelPath = modelPath
		else:
			# Use DNN models from the package installation directory
			module_dir = os.path.dirname(os.path.abspath(__file__))
			self.modelPath = os.path.join(module_dir, 'cv2_dnn_models')

		self.color = color

		self.conf_threshold = conf_threshold
		self.model_name      = model_name
		self.device          = device

		self.fps = _make_fps_dict(recheckInterval=5)

		self.deque = deque(maxlen=1)
		self.deque.append({'confidence': [], 'corners': [], 'landmarks': [], 'color': self.color})

		self.isThreadActive = False

		if (device == 'cpu'):
			backend_id = cv2.dnn.DNN_BACKEND_DEFAULT
			target_id  = cv2.dnn.DNN_TARGET_CPU
		else:
			backend_id = cv2.dnn.DNN_BACKEND_CUDA
			target_id  = cv2.dnn.DNN_TARGET_CUDA

		modelFile = os.path.join(self.modelPath, model_name)
		self.faceDetector = olab_utils._resolveFaceDetector(
			modelFile, (res_cols, res_rows), conf_threshold, backend_id, target_id)


	def _decorate(self, img, **kwargs):
		# print('idName:', idName, 'facedetect[idName]:', self.facedetect[idName].deque[0])
		# print(self.facedetect[idName].deque[0])
		olab_utils.decorateFaceDetect(img,
								   self.deque[0]['confidence'],
								   self.deque[0]['corners'],
								   self.deque[0]['color'], addText=True,
								   landmarks=self.deque[0]['landmarks'],
								   drawLandmarks=self.drawLandmarks)


	def _thread_FaceDetect(self):

		'''
		THIS IS A THREAD
		rate is in [Hz] (frames/second)
		self.camObject is the parent (from Camera).
		We are in self.camObject.facedetect['default]
		'''

		img_x_y  = (self.res_cols, self.res_rows)
		orig_x_y = (self.camObject.res_cols, self.camObject.res_rows)
		if (img_x_y == orig_x_y):
			resOption = None
		else:
			resOption = img_x_y

		while self.camObject.camOn:
			try:
				timeNow = time.time()

				# FIXME -- It would be nice to cut out the `if` statements...

				# Throttle things if we're going faster than capture speed
				if (self.fps.actual >= self.camObject.fps['capture'].actual):
					with self.camObject.condition:
						self.camObject.condition.wait(1)   # added a timeout, just to keep from getting permanently stuck here

				'''
				# FIXME -- This was copied from ROI and barcode.  Is facedetect as brittle?
				# This won't work if cam resolution has changed.
				if ((self.res_cols, self.res_rows) != (self.camObject.res_cols, self.camObject.res_rows)):
					raise Exception('Resolution changed. Stopping FaceDetect thread')
					# self.stop()
					# break
				'''

				img = self.camObject.getFrameCopy(resOption=resOption)
				(confidence, corners, landmarks) = olab_utils.detectFaces(
					img, self.faceDetector, img_x_y=img_x_y, orig_x_y=orig_x_y)

				# Add detection info to deque:
				self.deque.append({'confidence': confidence, 'corners': corners, 'landmarks': landmarks, 'color': self.color})

				# Do some post-processing:
				self.postFunction(self.postFunctionArgs)

				self.camObject.calcFramerate(self.fps, 'facedetect')

				self.camObject.reachback_pubCamStatus()
			except Exception as e:
				self.stop()
				self.camObject.logger.log(f'Error in facedetect {self.idName} thread: {e}', severity=olab_utils.SEVERITY_ERROR)
				break

			if (not self.isThreadActive):
				self.stop()
				self.camObject.logger.log(f'Stopping facedetect {self.idName} thread.', severity=olab_utils.SEVERITY_INFO)
				break

			# Simplified version of rospy.sleep
			delta = max(0, timeNow + self.threadSleep - time.time())
			if (delta > 0):
				time.sleep(delta)

		# If while loop stops, shut down facedetect:
		self.stop()


	def start(self):
		"""Start face detection thread at the configured frame rate.

		Launches a daemon thread that loads the DNN model, continuously processes
		frames for face detection, and stores results. The thread automatically
		throttles itself to match the camera's capture rate. Registers a decoration
		function to visualize detected faces with bounding boxes.
		"""
		try:
			'''
			# Add idName to self.decorations['facedetect']
			if (self.idName not in self.camObject.decorations['facedetect']):
				self.camObject.decorations['facedetect'].append(self.idName)
			'''
			# Add to decorations deque
			if (self.decorate):
				self.decorationID = int(time.time()*1000)
				self.camObject.dec['dequeAdd'].append({'function': self._decorate, 'idName': self.idName, 'decorationID': self.decorationID})

			self.camObject.logger.log(f'Starting facedetect {self.idName} thread at {self.fps_target} fps', severity=olab_utils.SEVERITY_INFO)

			faceThread = threading.Thread(target=self._thread_FaceDetect, args=())
			faceThread.daemon = True    # Allows your main script to exit, shutting down this thread, too.
			# Set before the thread runs so add*() duplicate guards see it immediately,
			# and so a stop() issued before the thread's first line is not overwritten.
			self.isThreadActive = True
			faceThread.start()

		except Exception as e:
			self.camObject.logger.log(f'Error in facedetect start: {e}.', severity=olab_utils.SEVERITY_ERROR)
			# Don't leave a stuck-active flag or a stray overlay from a failed start().
			self.isThreadActive = False
			self.stop()


	def stop(self):
		"""Stop face detection thread and clean up resources.

		Signals the detection thread to terminate, removes associated decorations,
		and clears the detection deque. Safe to call multiple times.
		"""
		try:
			if (self.idName in self.camObject.facedetect):
				'''
				# Remove idName from self.camObject.decorations['facedetect']
				if (self.idName in self.camObject.decorations['facedetect']):
					self.camObject.decorations['facedetect'].remove(self.idName)
				'''
				self.camObject.dec['dequeRemove'].append(self.decorationID)

				self.camObject.logger.log(f'Stopping FaceDetect {self.idName} thread.', severity=olab_utils.SEVERITY_INFO)

				self.isThreadActive = False
				self.deque.clear()

			else:
				self.camObject.logger.log(f'In stop, FaceDetect {self.idName} name is not defined', severity=olab_utils.SEVERITY_ERROR)
		except Exception as e:
			self.camObject.logger.log(f'Error in FaceDetect stop: {e}.', severity=olab_utils.SEVERITY_ERROR)


	def edit(self, fps_target=None, res_rows=None, res_cols=None):
		self.camObject.logger.log('Sorry, FaceDetect editing is not supported.', severity=olab_utils.SEVERITY_WARNING)



class _Timelapse():
	"""Internal timelapse photography feature class for automated image capture.

	This class captures camera frames at regular intervals and saves them to disk,
	enabling creation of timelapse videos. Capture runs in a separate thread with
	configurable timing, resolution, and duration limits.

	Attributes:
		camObject: Parent Camera instance managing this timelapse feature.
		idName (str): Unique identifier for this timelapse instance.
		outputDir (str): Directory path where captured images will be saved.
		timeLimitSec (float): Maximum capture duration in seconds, or None for unlimited.
		delayStartSec (float): Initial delay before starting capture.
		resOption (tuple): Target resolution as (width, height) in pixels.
		threadSleep (float): Time interval in seconds between photo captures.
		postPostFunction (callable): Callback invoked after timelapse completes.
		isThreadActive (bool): Flag indicating if timelapse thread is running.

	Key Methods:
		start(): Launches timelapse capture thread.
		stop(): Terminates timelapse thread and cleans up resources.
	"""
	def __init__(self, camObject, idName, outputDir, secBetwPhotos, timeLimitSec, delayStartSec, res_rows, res_cols, postPostFunction):
		"""Initialize timelapse capture feature.

		Args:
			camObject: Parent Camera instance.
			idName (str): Unique identifier for this timelapse.
			outputDir (str): Directory path for saving captured images.
			secBetwPhotos (float): Time interval in seconds between captures.
			timeLimitSec (float): Maximum duration in seconds, or None for unlimited.
			delayStartSec (float): Initial delay in seconds before first capture.
			res_rows (int): Target vertical resolution in pixels.
			res_cols (int): Target horizontal resolution in pixels.
			postPostFunction (callable): Callback executed after timelapse ends.
		"""
		try:
			self.camObject = camObject  # This is the parent!

			self.idName     = idName
			self.decorationID = None   # We're not going to use this.

			self.outputDir = outputDir
			# self.secBetwPhotos = secBetwPhotos
			self.timeLimitSec  = timeLimitSec
			self.delayStartSec = delayStartSec
			# self.res_rows = res_rows
			# self.res_cols = res_cols
			self.resOption = (res_cols, res_rows)   # (width x, height y)

			self.threadSleep = secBetwPhotos   # seconds

			# In other threads, this is where we do post-processing (per capture).
			# For timelapse, we have postPostProcessing (after thread ends)
			if (postPostFunction is None):
				self.postPostFunction = olab_utils._passFunction
			else:
				self.postPostFunction = postPostFunction
			self.isThreadActive = False

		except Exception as e:
			self.camObject.logger.log(f'Error in Timelapse init: {e}.', severity=olab_utils.SEVERITY_ERROR)

	def _thread_Timelapse(self):
		'''
		THIS IS A THREAD
		rate is in [Hz] (frames/second)
		self.camObject is the parent (from Camera).
		We are in self.camObject.timelapse['default]
		'''

		# Add a delayed start
		time.sleep(self.delayStartSec)

		# Create directory (if it does not already exist)
		if (not os.path.exists(self.outputDir)):
			print('Directory {} does not exist.  Making it now.'.format(self.outputDir))
			os.makedirs(self.outputDir, exist_ok=True)

		startTime = time.time()

		while self.camObject.camOn:
			try:
				timeNow = time.time()

				# Save Photo self.camObject.getFrameCopy( change res )
				self.camObject.takePhotoLocal(path=self.outputDir, filename=None, resOption=self.resOption)
				# (roiSuccess, roiBox) = olab_utils.roiTrack(self.roiTracker, self.camObject.getFrameCopy())

				# Add detection info to deque:
				# self.deque.append({'success': roiSuccess, 'box': roiBox, 'color': self.color})

				# In other threads, this is where we do post-processing (per capture).
				# For timelapse, we have postPostProcessing (after thread ends)
				# Do some post-processing:
				# self.postFunction()

				# self.camObject.calcFramerate(self.fps, 'roi')

				self.camObject.reachback_pubCamStatus()
			except Exception as e:
				self.stop()
				self.camObject.logger.log(f'Error in Timelapse {self.idName} thread: {e}', severity=olab_utils.SEVERITY_ERROR)
				break

			if (not self.isThreadActive):
				self.stop()
				self.camObject.logger.log(f'Stopping Timelapse {self.idName} thread.', severity=olab_utils.SEVERITY_INFO)
				break

			# Simplified version of rospy.sleep
			delta = max(0, timeNow + self.threadSleep - time.time())
			if (delta > 0):
				time.sleep(delta)

			# Check for hitting time limit
			if (self.timeLimitSec is not None):
				if ((time.time() - startTime) >= self.timeLimitSec):
					self.stop()
					self.camObject.logger.log(f'Stopping Timelapse {self.idName} thread; time limit reached', severity=olab_utils.SEVERITY_INFO)
					break

		# If while loop stops, shut down timelapse:
		self.stop()

	def start(self):
		"""Start timelapse capture thread with configured intervals.

		Launches a daemon thread that waits for the initial delay, creates the output
		directory if needed, and begins capturing photos at regular intervals. The
		thread automatically stops when the time limit is reached (if specified) or
		when explicitly stopped.
		"""
		try:
			# Not using decorations deque
			'''
			self.decorationID = int(time.time()*1000)
			self.camObject.dec['dequeAdd'].append({'function': self._decorate, 'idName': self.idName, 'decorationID': self.decorationID})
			'''

			self.camObject.logger.log(f'Starting Timelapse thread {self.idName} at {self.threadSleep} sec between photos', severity=olab_utils.SEVERITY_INFO)

			tlThread = threading.Thread(target=self._thread_Timelapse, args=())
			tlThread.daemon = True    # Allows your main script to exit, shutting down this thread, too.
			# Set before the thread runs so add*() duplicate guards see it immediately,
			# and so a stop() issued before the thread's first line is not overwritten.
			self.isThreadActive = True
			tlThread.start()
		except Exception as e:
			self.camObject.logger.log(f'Error in Timelapse start: {e}.', severity=olab_utils.SEVERITY_ERROR)
			# Don't leave a stuck-active flag or a stray overlay from a failed start().
			self.isThreadActive = False
			self.stop()

	def stop(self):
		"""Stop timelapse capture thread.

		Signals the capture thread to terminate after completing the current photo.
		The post-processing callback is invoked after the thread stops. Safe to call
		multiple times.
		"""
		try:
			if (self.idName in self.camObject.timelapse):

				self.camObject.logger.log(f'Stopping timelapse {self.idName} thread.', severity=olab_utils.SEVERITY_INFO)

				self.isThreadActive = False
				# self.deque.clear()
			else:
				self.camObject.logger.log(f'In stop, timelapse {self.idName} name is not defined', severity=olab_utils.SEVERITY_ERROR)
		except Exception as e:
			self.camObject.logger.log(f'Error in timelapse stop: {e}.', severity=olab_utils.SEVERITY_ERROR)




class _ROI():
	"""Internal region-of-interest tracking feature class using OpenCV trackers.

	This class tracks a specified rectangular region in camera frames using OpenCV's
	object tracking algorithms. The tracker continuously updates the ROI position as
	objects move, running in a separate thread at a specified frame rate.

	Attributes:
		camObject: Parent Camera instance managing this ROI tracker.
		idName (str): Unique identifier for this ROI tracker instance.
		roiBB (tuple): Initial bounding box as (x, y, width, height).
		roiTracker: OpenCV tracker object for ROI tracking.
		res_rows (int): Vertical resolution in pixels (must match camera).
		res_cols (int): Horizontal resolution in pixels (must match camera).
		fps_target (float): Target tracking rate in frames per second.
		postFunction (callable): Callback function invoked after each tracking update.
		color (tuple): RGB color for visualization of tracked ROI.
		deque (collections.deque): Thread-safe storage for latest tracking results.
		fps (dict): Frame rate tracking metrics for this tracker.
		isThreadActive (bool): Flag indicating if tracking thread is running.

	Key Methods:
		start(): Launches ROI tracking thread.
		stop(): Terminates tracking thread and cleans up resources.

	Note:
		ROI tracking requires the camera resolution to remain constant. The thread
		will terminate if resolution changes are detected.
	"""
	def __init__(self, camObject, idName, roiTrackerName, roiBB, fps_target, postFunction, color, decorate=True):
		"""Initialize region-of-interest tracking feature.

		Args:
			camObject: Parent Camera instance.
			idName (str): Unique identifier for this ROI tracker.
			roiTrackerName (str): Name (case-insensitive) of the OpenCV tracker
				algorithm to use -- must be a key of olab_utils.OPENCV_OBJECT_TRACKERS
				(after lowercasing). Normally validated and normalized by the caller
				(Camera.addROI()) before this runs; the lookup here is a safety net
				for direct construction.
			roiBB (tuple): Initial bounding box as (x, y, width, height).
			fps_target (float): Target tracking rate in Hz.
			postFunction (callable): Callback executed after each tracking update.
			color (tuple): RGB color tuple for ROI box visualization.
			decorate (bool): Whether to register this feature's tracking-box overlay on
				the streamed frame. Default True.
		"""
		try:
			self.camObject = camObject  # This is the parent!

			self.idName     = idName
			self.decorate = decorate
			self.decorationID = None

			self.roiBB      = roiBB  #  (x, y, w, h)
			# Safety net: Camera.addROI() already validates/normalizes roiTrackerName
			# and returns before constructing _ROI for an unavailable name -- this
			# only matters for direct construction, which real callers shouldn't do.
			trackerFactory = olab_utils.OPENCV_OBJECT_TRACKERS.get(str(roiTrackerName).lower())
			if (trackerFactory is None):
				raise ValueError(
					f"tracker '{roiTrackerName}' is not available in the installed OpenCV "
					f"build (available: {sorted(olab_utils.OPENCV_OBJECT_TRACKERS)}). "
					"Trackers other than 'mil' require opencv-contrib-python; 'mil' "
					"(any case) is always available on a clean opencv-python install.")
			self.roiTracker = trackerFactory()
			self.roiTracker.init(self.camObject.getFrameCopy(), self.roiBB)

			# We must maintain same resolution as the camera feed.
			self.res_rows = self.camObject.res_rows
			self.res_cols = self.camObject.res_cols
			self.resolution = f'{self.res_cols}x{self.res_rows}'

			self.fps_target  = fps_target		# Hz
			self.threadSleep = 1/fps_target		# seconds

			if (postFunction is None):
				self.postFunction = olab_utils._passFunction
			else:
				self.postFunction = postFunction

			self.color = color

			self.fps = _make_fps_dict(recheckInterval=5)

			self.deque = deque(maxlen=1)
			self.deque.append({'success': False, 'box': [], 'color': self.color})

			self.isThreadActive = False

		except Exception as e:
			self.camObject.logger.log(f'Error in ROI init: {e}.', severity=olab_utils.SEVERITY_ERROR)


	def _decorate(self, img, **kwargs):
		if (self.deque[0]['success']):
			olab_utils.roiDrawBox(img, self.deque[0]['box'], self.deque[0]['color'])

	def _thread_ROI(self):
		'''
		THIS IS A THREAD
		rate is in [Hz] (frames/second)
		self.camObject is the parent (from Camera).
		We are in self.camObject.roi['default]
		'''

		while self.camObject.camOn:
			try:
				timeNow = time.time()

				# FIXME -- It would be nice to cut out the `if` statements...

				# Throttle things if we're going faster than capture speed
				if (self.fps.actual >= self.camObject.fps['capture'].actual):
					with self.camObject.condition:
						self.camObject.condition.wait(1)   # added a timeout, just to keep from getting permanently stuck here

				# This won't work if cam resolution has changed.
				if ((self.res_cols, self.res_rows) != (self.camObject.res_cols, self.camObject.res_rows)):
					raise Exception('Resolution changed. Stopping ROI thread')
					# self.stop()
					# break

				(roiSuccess, roiBox) = olab_utils.roiTrack(self.roiTracker, self.camObject.getFrameCopy())

				# Add detection info to deque:
				self.deque.append({'success': roiSuccess, 'box': roiBox, 'color': self.color})

				# Do some post-processing:
				self.postFunction()

				self.camObject.calcFramerate(self.fps, 'roi')

				self.camObject.reachback_pubCamStatus()
			except Exception as e:
				self.stop()
				self.camObject.logger.log(f'Error in ROI {self.idName} thread: {e}', severity=olab_utils.SEVERITY_ERROR)
				break

			if (not self.isThreadActive):
				self.stop()
				self.camObject.logger.log(f'Stopping ROI {self.idName} thread.', severity=olab_utils.SEVERITY_INFO)
				break

			# Simplified version of rospy.sleep
			delta = max(0, timeNow + self.threadSleep - time.time())
			if (delta > 0):
				time.sleep(delta)

		# If while loop stops, shut down roi:
		self.stop()


	def start(self):
		"""Start ROI tracking thread at the configured frame rate.

		Launches a daemon thread that continuously tracks the region of interest
		across frames, updating the bounding box position. The thread automatically
		throttles itself to match the camera's capture rate. Registers a decoration
		function to visualize the tracked ROI on the video stream.
		"""
		try:
			'''
			# Add 'default' to self.decorations['roi']
			if (self.idName not in self.camObject.decorations['roi']):
				self.camObject.decorations['roi'].append(self.idName)
			'''
			# Add to decorations deque
			if (self.decorate):
				self.decorationID = int(time.time()*1000)
				self.camObject.dec['dequeAdd'].append({'function': self._decorate, 'idName': self.idName, 'decorationID': self.decorationID})

			self.camObject.logger.log(f'Starting ROI thread {self.idName} at {self.fps_target} fps', severity=olab_utils.SEVERITY_INFO)

			roiThread = threading.Thread(target=self._thread_ROI, args=())
			roiThread.daemon = True    # Allows your main script to exit, shutting down this thread, too.
			# Set before the thread runs so add*() duplicate guards see it immediately,
			# and so a stop() issued before the thread's first line is not overwritten.
			self.isThreadActive = True
			roiThread.start()
		except Exception as e:
			self.camObject.logger.log(f'Error in ROI start: {e}.', severity=olab_utils.SEVERITY_ERROR)
			# Don't leave a stuck-active flag or a stray overlay from a failed start().
			self.isThreadActive = False
			self.stop()


	def stop(self):
		"""Stop ROI tracking thread and clean up resources.

		Signals the tracking thread to terminate, removes associated decorations,
		and clears the tracking deque. Safe to call multiple times.
		"""
		try:
			if (self.idName in self.camObject.roi):
				'''
				# Remove idName from self.camObject.decorations['roi']
				if (self.idName in self.camObject.decorations['roi']):
					self.camObject.decorations['roi'].remove(self.idName)
				'''
				self.camObject.dec['dequeRemove'].append(self.decorationID)

				self.camObject.logger.log(f'Stopping ROI {self.idName} thread.', severity=olab_utils.SEVERITY_INFO)

				self.isThreadActive = False
				self.deque.clear()
			else:
				self.camObject.logger.log(f'In stop, ROI {self.idName} name is not defined', severity=olab_utils.SEVERITY_ERROR)
		except Exception as e:
			self.camObject.logger.log(f'Error in ROI stop: {e}.', severity=olab_utils.SEVERITY_ERROR)


	def edit(self):
		self.camObject.logger.log('Sorry, ROI editing is not supported.', severity=olab_utils.SEVERITY_WARNING)


class _Ultralytics():
	"""Internal Ultralytics YOLO feature class for object detection and tracking.

	This class performs real-time object detection, classification, segmentation, pose
	estimation, or tracking using Ultralytics YOLO models. Processing runs continuously
	in a separate thread at a specified frame rate, supporting various YOLO tasks.

	Attributes:
		camObject: Parent Camera instance managing this YOLO feature.
		idName (str): Task identifier ("detect", "classify", "pose", "obb", "track", "segment").
		model_name (str): YOLO model filename (e.g., "yolo11n.pt", "yolo11n-seg.pt").
		model: Loaded Ultralytics YOLO model instance.
		res_rows (int): Target vertical resolution in pixels.
		res_cols (int): Target horizontal resolution in pixels.
		fps_target (float): Target inference rate in frames per second.
		postFunction (callable): Callback function invoked after each inference cycle.
		postFunctionArgs (dict): Arguments passed to the post-processing callback.
		color (tuple): RGB color for visualization of detections.
		conf_threshold (float): Minimum confidence threshold for detections.
		verbose (bool): Whether to print detailed inference information.
		drawBox (bool): Whether to draw bounding boxes on detections.
		drawLabel (bool): Whether to draw class labels on detections.
		maskOutline (bool): Whether to draw mask outlines for segmentation.
		deque (collections.deque): Thread-safe storage for latest inference results.
		fps (dict): Frame rate tracking metrics for this feature.
		isThreadActive (bool): Flag indicating if inference thread is running.

	Key Methods:
		start(): Launches YOLO inference thread.
		stop(): Terminates inference thread and cleans up resources.
	"""
	def __init__(self, camObject, idName, res_rows, res_cols, fps_target, postFunction, postFunctionArgs, color, conf_threshold, model_name, verbose, drawBox, drawLabel, maskOutline, decorate=True, device='cpu'):
		"""Initialize Ultralytics YOLO feature.

		Args:
			camObject: Parent Camera instance.
			idName (str): Task type ("detect", "classify", "pose", "obb", "track", "segment").
			res_rows (int): Target vertical resolution in pixels.
			res_cols (int): Target horizontal resolution in pixels.
			fps_target (float): Target inference rate in Hz.
			postFunction (callable): Callback executed after each inference cycle.
			postFunctionArgs (dict): Arguments for post-processing callback.
			color (tuple): RGB color tuple for visualization.
			conf_threshold (float): Minimum confidence (0.0-1.0) for detections.
			model_name (str): YOLO model filename to load.
			verbose (bool): Enable detailed inference logging.
			drawBox (bool): Draw bounding boxes on detections, or None for auto.
			drawLabel (bool): Draw class labels on detections, or None for auto.
			maskOutline (bool): Draw mask outlines for segmentation tasks.
			decorate (bool): Whether to register this feature's detection overlay on the
				streamed frame. Default True.
			device (str): Local Ultralytics inference device.
		"""
		self.camObject = camObject  # This is the parent!

		try:
			from ultralytics import YOLO
		except Exception as e:
			self.camObject.logger.log(f'Error in ultralytics import: {e}.', severity=olab_utils.SEVERITY_ERROR)
			return

		try:
			self.idName   = idName          # "detect", "classify", "pose", "obb", "track", or "segment"
			self.decorate = decorate
			self.model_name = model_name    # "yolo11n.pt", "yolo11n-cls.pt", etc
			self.model = YOLO(model_name)
			self.device = device
			self.verbose = verbose
			if (drawBox is None):
				if (idName == 'pose'):
					self.drawBox = False
				else:
					self.drawBox = True
			else:
				self.drawBox = drawBox
			if (drawLabel is None):
				self.drawLabel = self.drawBox
			else:
				self.drawLabel = drawLabel
			self.maskOutline = maskOutline

			self.decorationID = None   # FIXU -- What will this be?

			self.res_rows = res_rows
			self.res_cols = res_cols
			self.resolution = f'{res_cols}x{res_rows}'

			self.fps_target  = fps_target		# Hz
			self.threadSleep = 1/fps_target		# seconds

			self.postFunctionArgs = postFunctionArgs
			self.postFunctionArgs['idName'] = idName
			if (postFunction is None):
				self.postFunction = olab_utils._passFunction
			else:
				self.postFunction = postFunction

			self.color = color

			self.conf_threshold = conf_threshold

			self.fps = _make_fps_dict(recheckInterval=5)

			self.deque = deque(maxlen=1)
			self.deque.append(self._initDeque())

			self.isThreadActive = False

		except Exception as e:
			self.camObject.logger.log(f'Error in ultralytics init: {e}.', severity=olab_utils.SEVERITY_ERROR)

	def _decorate(self, img, **kwargs):
		# print('idName:', idName, 'ultralytics[idName]:', self.ultralytics[idName].deque[0])
		# print(self.ultralytics[idName].deque[0])
		olab_utils.decorateUltralytics(img, self.res_cols, self.res_rows, self.idName, self.deque[0], self.drawBox, self.drawLabel, self.maskOutline, self.color)
		# FIXU -- Needs to match deque as defined in __init__

	def _initDeque(self):
		return {'class': [], 'class_conf': [], 'is_track': False, 'id': [],
				'xywh': [], 'xyxy': [],
				'xywhr': [], 'xyxyxyxy': [],
				'keypoints': [], 'keypoints_conf': [],
				'masks_data': [], 'masks_xy': []}

	def _to_np(self, x):
		'''
		Converts Cuda tensor to numpy array
		Tensor -> NumPy on CPU; passthrough for NumPy arrays.
		'''
		if isinstance(x, np.ndarray):
			return x
		else:
			return x.detach().cpu().numpy()

		# I'm trying to avoid importing torch
		# if isinstance(x, torch.Tensor):
		#	return x.detach().cpu().numpy()

		raise TypeError(f"Unsupported type: {type(x)}")


	def _processResults(self, results):
		dequeInfo = self._initDeque()

		np_res  = np.array([self.res_cols, self.res_rows])
		np_res2 = np.array([self.res_cols, self.res_rows, self.res_cols, self.res_rows])

		if results[0].boxes is not None:
			bx = results[0].boxes
			dequeInfo['xywh'] = (self._to_np(bx.xywhn)*(np_res2)).astype(int).tolist()
			# dequeInfo['xywhn'] = bx.xywhn.tolist()
			# dequeInfo['xywhr'] = []
			dequeInfo['xyxy'] = (self._to_np(bx.xyxyn)*(np_res2)).astype(int).tolist()
			# dequeInfo['xyxyn'] = bx.xyxyn.tolist()
			# dequeInfo['xyxyxyxy'] = []
		elif results[0].obb is not None:
			bx = results[0].obb
			# dequeInfo['xywh'] = []
			dequeInfo['xywhr'] = self._to_np(bx.xywhr).tolist()    # This is the center point of obb, in original resolution
			# dequeInfo['xywhrn'] = bx.xywhrn.tolist()  # There's no such thing as `xywhrn`
			# dequeInfo['xyxy'] = []
			dequeInfo['xyxyxyxy'] = (self._to_np(bx.xyxyxyxyn)*(np_res)).astype(int).tolist()
			# dequeInfo['xyxyxyxyn'] = bx.xyxyxyxyn.tolist()

		else:
			bx = None
			'''
			dequeInfo['class'] = []
			dequeInfo['class_conf'] = []
			dequeInfo['is_track'] = False
			dequeInfo['id'] = []
			dequeInfo['xywh'] = []
			dequeInfo['xywhr'] = []
			dequeInfo['xyxy'] = []
			dequeInfo['xyxyxyxy'] = []
			'''

		if bx is not None:
			dequeInfo['class'] = [results[0].names.get(key) for key in bx.cls.tolist()]
			dequeInfo['class_conf'] = bx.conf.tolist()
			dequeInfo['is_track'] = bx.is_track
			dequeInfo['id'] = bx.id.tolist() if bx.id is not None else []

		if (results[0].keypoints is not None):
			# dequeInfo['keypoints'] = results[0].keypoints.xyn.tolist() if results[0].keypoints.xyn is not None else []
			# dequeInfo['keypoints'] = (results[0].keypoints.xyn*np_res).int().tolist() if results[0].keypoints.xyn is not None else []
			dequeInfo['keypoints'] = (self._to_np(results[0].keypoints.xyn)*np_res).astype(int) if results[0].keypoints.has_visible else []
			dequeInfo['keypoints_conf'] = self._to_np(results[0].keypoints.conf).tolist() if results[0].keypoints.conf is not None else []
		# else:
		# 	dequeInfo['keypoints'] = []
		#	dequeInfo['keypoints_conf'] = []

		if (results[0].masks is not None):
			for i in range(0, len(results[0].masks.data)):
				dequeInfo['masks_data'].append(
					cv2.resize(self._to_np(results[0].masks.data[i]), np_res, interpolation=cv2.INTER_LINEAR).round())
				dequeInfo['masks_xy'].append((self._to_np(results[0].masks.xyn[i])*np_res).astype(int))
		# else:
		#	dequeInfo['masks_data'] = []
		#	dequeInfo['masks_xy'] = []

		return(dequeInfo)

	def _thread_Ultralytics(self):

		'''
		THIS IS A THREAD
		rate is in [Hz] (frames/second)
		self.camObject is the parent (from Camera).
		We are in self.camObject.ultralytics[idName]
		'''

		while self.camObject.camOn:
			try:
				timeNow = time.time()

				# FIXME -- It would be nice to cut out the `if` statements...

				# Throttle things if we're going faster than capture speed
				if (self.fps.actual >= self.camObject.fps['capture'].actual):
					with self.camObject.condition:
						self.camObject.condition.wait(1)   # added a timeout, just to keep from getting permanently stuck here


				# Predict or Track?
				if (self.idName == 'track'):
					results = self.model.track(self.camObject.getFrameCopy(), stream=False, persist=True, conf=self.conf_threshold, verbose=self.verbose, device=self.device)
				else:
					results = self.model.predict(self.camObject.getFrameCopy(), stream=False, conf=self.conf_threshold, verbose=self.verbose, device=self.device)
					# FIXME -- Can also specify a subset of classes/objects to detect.
					# See https://docs.ultralytics.com/modes/predict/#inference-arguments

				# Process the results
				dequeInfo = self._processResults(results)

				# Add detection info to deque:
				self.deque.append(dequeInfo)

				# Do some post-processing:
				self.postFunctionArgs['results'] = results
				self.postFunction(self.postFunctionArgs)

				self.camObject.calcFramerate(self.fps, 'ultralytics')

				self.camObject.reachback_pubCamStatus()
			except Exception as e:
				self.stop()
				self.camObject.logger.log(f'Error in ultralytics {self.idName} thread: {e}', severity=olab_utils.SEVERITY_ERROR)
				break

			if (not self.isThreadActive):
				self.stop()
				self.camObject.logger.log(f'Stopping ultralytics {self.idName} thread.', severity=olab_utils.SEVERITY_INFO)
				break

			# Simplified version of rospy.sleep
			delta = max(0, timeNow + self.threadSleep - time.time())
			if (delta > 0):
				time.sleep(delta)

		# If while loop stops, shut down ultralytics:
		self.stop()

	def edit(self, *args, **kwargs):
		self.camObject.logger.log('Sorry, ultralytics editing is not yet supported.', severity=olab_utils.SEVERITY_WARNING)

	def start(self):
		"""Start YOLO inference thread at the configured frame rate.

		Launches a daemon thread that continuously runs YOLO inference on camera
		frames, processes results, and stores detections. The thread automatically
		throttles itself to match the camera's capture rate. Registers a decoration
		function to visualize detections with boxes, labels, masks, or keypoints
		depending on the task type.
		"""
		try:
			self.camObject.logger.log(f'Starting Ultralytics {self.idName} thread at {self.fps_target} fps', severity=olab_utils.SEVERITY_INFO)

			ultraThread = threading.Thread(target=self._thread_Ultralytics, args=())
			ultraThread.daemon = True    # Allows your main script to exit, shutting down this thread, too.
			# Set before the thread runs so add*() duplicate guards see it immediately,
			# and so a stop() issued before the thread's first line is not overwritten.
			self.isThreadActive = True
			ultraThread.start()

			# Add to decorations deque
			if (self.decorate):
				self.decorationID = int(time.time()*1000)
				self.camObject.dec['dequeAdd'].append({'function': self._decorate, 'idName': self.idName, 'decorationID': self.decorationID})

		except Exception as e:
			self.camObject.logger.log(f'Error in ultralytics start: {e}.', severity=olab_utils.SEVERITY_ERROR)
			# Don't leave a stuck-active flag or a stray overlay from a failed start().
			self.isThreadActive = False
			self.stop()


	def stop(self):
		"""Stop YOLO inference thread and clean up resources.

		Signals the inference thread to terminate, removes associated decorations,
		and clears the detection deque. Safe to call multiple times.
		"""
		try:
			if (self.idName in self.camObject.ultralytics):
				'''
				# Remove idName from self.camObject.decorations['ultralytics']
				if (self.idName in self.camObject.decorations['ultralytics']):
					self.camObject.decorations['ultralytics'].remove(self.idName)
				'''
				self.camObject.dec['dequeRemove'].append(self.decorationID)

				self.camObject.logger.log(f'Stopping Ultralytics {self.idName} thread.', severity=olab_utils.SEVERITY_INFO)

				self.isThreadActive = False
				self.deque.clear()
			else:
				self.camObject.logger.log(f'In stop, ultralytics {self.idName} dictionary is not defined', severity=olab_utils.SEVERITY_ERROR)
		except Exception as e:
			self.camObject.logger.log(f'Error in ultralytics stop: {e}.', severity=olab_utils.SEVERITY_ERROR)


class _RFDETR():
	"""Local RF-DETR feature thread; imports optional dependencies lazily."""
	_MODEL_CLASSES = {
		('detect', 'nano'): 'RFDETRNano', ('detect', 'small'): 'RFDETRSmall',
		('detect', 'medium'): 'RFDETRMedium', ('detect', 'large'): 'RFDETRLarge',
		('segment', 'nano'): 'RFDETRSegNano', ('segment', 'small'): 'RFDETRSegSmall',
		('segment', 'medium'): 'RFDETRSegMedium', ('segment', 'large'): 'RFDETRSegLarge',
	}

	def __init__(self, camObject, idName, task, model_variant, weights_path, res_rows, res_cols,
				 fps_target, postFunction, postFunctionArgs, color, conf_threshold, tracker,
				 drawBox, drawLabel, maskOutline, decorate=True, device='cpu'):
		self.camObject, self.idName, self.task = camObject, idName, task
		self.res_rows, self.res_cols, self.fps_target = res_rows, res_cols, fps_target
		self.threadSleep = 1 / fps_target
		self.color, self.conf_threshold = color, conf_threshold
		self.drawBox = True if drawBox is None else drawBox
		self.drawLabel = self.drawBox if drawLabel is None else drawLabel
		self.maskOutline, self.decorate = maskOutline, decorate
		self.decorationID = None
		self.postFunction = postFunction or olab_utils._passFunction
		self.postFunctionArgs = dict(postFunctionArgs or {})
		self.postFunctionArgs['idName'] = idName
		self.fps = _make_fps_dict(recheckInterval=5)
		self.deque = deque(maxlen=1)
		self.deque.append(self._empty_result())
		self.isThreadActive = False
		self._thread = None
		try:
			import rfdetr
			model_class = getattr(rfdetr, self._MODEL_CLASSES[(task, model_variant)])
			model = model_class(pretrain_weights=weights_path, device=device)
			tracker_object = None
			if tracker == 'bytetrack':
				from trackers import ByteTrackTracker
				tracker_object = ByteTrackTracker(frame_rate=float(fps_target))
			self.model = model
			self.tracker = tracker_object
		except Exception as e:
			self.camObject.logger.log(f'Error in RF-DETR import/init: {e}', severity=olab_utils.SEVERITY_ERROR)

	def _empty_result(self):
		return {'class': [], 'class_id': [], 'class_conf': [], 'xyxy': [], 'track_id': [], 'masks': [], 'detections': None}

	def _normalise(self, detections):
		data = getattr(detections, 'data', {}) or {}
		class_ids = [] if getattr(detections, 'class_id', None) is None else np.asarray(detections.class_id).astype(int).tolist()
		classes = data.get('class_name', [])
		classes = np.asarray(classes).tolist() if len(classes) else [str(value) for value in class_ids]
		confidence = [] if getattr(detections, 'confidence', None) is None else np.asarray(detections.confidence).astype(float).tolist()
		track_ids = [] if self.tracker is None or getattr(detections, 'tracker_id', None) is None else np.asarray(detections.tracker_id).astype(int).tolist()
		masks = [] if getattr(detections, 'mask', None) is None else list(detections.mask)
		return {'class': classes, 'class_id': class_ids, 'class_conf': confidence,
				'xyxy': np.asarray(detections.xyxy).astype(int).tolist(), 'track_id': track_ids,
				'masks': masks, 'detections': detections}

	def _decorate(self, img, **kwargs):
		olab_utils.decorateRFDETR(img, self.deque[0], self.drawBox, self.drawLabel, self.maskOutline, self.color)

	def _thread_RFDETR(self):
		self.isThreadActive = True
		while self.camObject.camOn and self.isThreadActive:
			try:
				timeNow = time.time()
				if self.fps.actual >= self.camObject.fps['capture'].actual:
					with self.camObject.condition:
						self.camObject.condition.wait(1)
				img = self.camObject.getFrameCopy(resOption=(self.res_cols, self.res_rows))
				rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
				detections = self.model.predict(rgb, threshold=self.conf_threshold, include_source_image=False)
				if self.tracker is not None:
					detections = self.tracker.update(detections)
				result = self._normalise(detections)
				self.deque.append(result)
				args = dict(self.postFunctionArgs)
				args.update({'result': result, 'detections': detections})
				self.postFunction(args)
				self.camObject.calcFramerate(self.fps, 'rfdetr')
				self.camObject.reachback_pubCamStatus()
			except Exception as e:
				self.camObject.logger.log(f'Error in RF-DETR {self.idName} thread: {e}', severity=olab_utils.SEVERITY_ERROR)
				break
			delta = max(0, timeNow + self.threadSleep - time.time())
			if delta:
				time.sleep(delta)
		self.stop()

	def start(self):
		if not hasattr(self, 'model'):
			return
		if self.decorate:
			self.decorationID = int(time.time() * 1000)
			self.camObject.dec['dequeAdd'].append({'function': self._decorate, 'idName': self.idName, 'decorationID': self.decorationID})
		self._thread = threading.Thread(target=self._thread_RFDETR, daemon=True)
		self._thread.start()

	def stop(self):
		if not self.isThreadActive and not self.deque:
			return
		self.isThreadActive = False
		thread, self._thread = self._thread, None
		if thread is not None and thread is not threading.current_thread():
			thread.join(timeout=3.0)
			if thread.is_alive():
				self.camObject.logger.log(f'RF-DETR {self.idName} stop timed out waiting for in-flight inference', severity=olab_utils.SEVERITY_WARNING)
		if self.decorationID is not None:
			self.camObject.dec['dequeRemove'].append(self.decorationID)
			self.decorationID = None
		self.deque.clear()


