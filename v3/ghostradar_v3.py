#!/usr/bin/env python3
"""GhostRadar V3 | private, in-memory Wi-Fi CSI motion lab.

Run with the GhostRadar Python interpreter (NumPy required):
    ~/GhostRadar/.venv/bin/python ghostradar_v3.py
    ~/GhostRadar/.venv/bin/python ghostradar_v3.py --self-test
    ~/GhostRadar/.venv/bin/python ghostradar_v3.py --serial /dev/ttyUSB0

Default: read-only snapshots from V2 on 127.0.0.1:8000. Direct mode:
stop V2 first, then read the classic ESP32's 128-byte CSV feed on Linux.
No flashing. No telemetry. Local UI on 127.0.0.1:8010. Ctrl+C to stop.
Only run in an authorized space with the knowledge of its occupants.
"""
from __future__ import annotations

import argparse
import fcntl
import gzip
import http.client
import json
import math
import os
from pathlib import Path
import re
import secrets
import select
import sys
import termios
import threading
import time
import unittest
from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HOST = '127.0.0.1'
V2_PORT = 8000
GAP = 0.50
MIN_BINS = 24
WARM = 0.60
WINDOW = 0.70
PERIOD = 0.1
LEAD = 5.0
CAL_SECONDS = 30.0
# First state, then a transition period, then the second state.
STAGES = [('Still', 15.0), ('Get ready to walk', 5.0),
          ('Walking', 15.0), ('Settle', 5.0), ('Still again', 10.0)]
MAX_INTERRUPTION = 2.0
CLOCK = time.monotonic


@dataclass
class Frame:
    seq: int
    radio: tuple
    rssi: int
    amp: np.ndarray
    device_us: int | None = None
    v2_state: str | None = None
    rate: float | None = None
    uptime: float | None = None


def integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError('Invalid frame field')
    return value


def radio_key(channel, width):
    if width not in (20, 40):
        raise ValueError('Expected 20 or 40 MHz')
    return (integer(channel, 1, 14), int(width), 64)


def mask_bins(amp, first_bad):
    if integer(first_bad, 0, 1):
        amp[:2] = np.nan
    amp[amp <= 0.5] = np.nan
    return amp


def parse_serial(raw):
    """The classic 25-column CSI_DATA format in the supplied router example."""
    if len(raw) > 2048 or not raw.startswith(b'CSI_DATA,'):
        raise ValueError('Unexpected CSV')
    parts = raw.strip().split(b',', 24)
    if len(parts) != 25 or int(parts[22]) != 128:
        raise ValueError('Expected 128 bytes')
    payload = parts[24]
    if not (payload.startswith(b'"[') and payload.endswith(b']"')):
        raise ValueError('Bad payload')
    tokens = payload[2:-2].split(b',')
    if len(tokens) != 128 or not all(SIGNED.fullmatch(t) for t in tokens):
        raise ValueError('Invalid samples')
    a = np.array([int(x) for x in tokens], dtype=np.float32)
    if (a < -128).any() or (a > 127).any():
        raise ValueError('Out of range')
    amp = mask_bins(np.hypot(a[::2], a[1::2]), int(parts[23]))
    bw = integer(int(parts[7]), 0, 1)
    # Some C printf formats emit the 32-bit microsecond timestamp as signed.
    stamp = integer(int(parts[18]), -(1 << 31), 0xffffffff) & 0xffffffff
    return Frame(integer(int(parts[1]), 0, 2**63-1),
                 radio_key(int(parts[16]), 40 if bw else 20),
                 integer(int(parts[3]), -127, 0), amp, stamp)


SIGNED = re.compile(rb'-?[0-9]{1,3}')


def parse_snapshot(s):
    con, radio, c = s['connection'], s['radio'], s['counters']
    if con.get('status') != 'connected' or con.get('has_fresh_data') is not True:
        return None
    sub = s['subcarriers']
    amp = np.array(sub['amplitudes'], dtype=np.float32)
    mask = np.asarray(sub['active_mask'])
    if (amp.shape != (64,) or mask.shape != (64,) or mask.dtype.kind != 'b'
            or not np.isfinite(amp).all() or np.any((amp < 0) | (amp > 182))
            or radio['payload_len'] != 128):
        raise ValueError('Expected 64 subcarriers')
    amp[~mask] = np.nan
    mask_bins(amp, radio['first_word_invalid'])
    rate = c.get('packet_rate_hz')
    if type(rate) not in (int, float) or not 0 <= rate < 10000:
        rate = None
    up = con.get('uptime_s')
    if type(up) not in (int, float) or not 0 <= up < 1e10:
        up = None
    state = s.get('motion', {}).get('state')
    if state not in ('Calm environment', 'Possible motion', 'Motion detected'):
        state = None
    return Frame(integer(c['valid_packets'], 0, 2**63-1),
                 radio_key(radio['channel'], radio['bandwidth_mhz']),
                 integer(radio['rssi'], -127, 0), amp,
                 v2_state=state, rate=rate, uptime=up)


def normalize(amp):
    """Remove common multiplicative gain. Invalid bins stay masked."""
    valid = np.isfinite(amp)
    if valid.sum() < MIN_BINS:
        return None
    return np.clip(amp / max(float(np.median(amp[valid])), 0.5), 0, 6)


def features(window):
    # Require bin coverage across time, without discarding the whole bin
    # if an individual frame lacks a sample. Exclude poorly observed windows.
    a = np.stack([v for _, v in window])
    stable = np.isfinite(a).sum(axis=0) >= math.ceil(0.75 * len(a))
    if stable.sum() < MIN_BINS:
        return None
    selected = a[:, stable]
    # Median absolute deviation resists an isolated burst. A second measure
    # detects sustained spectral shape changes across the two half windows.
    center = np.nanmedian(selected, axis=0)
    jitter = np.nanmedian(np.abs(selected - center), axis=0)
    split = len(a) // 2
    early = np.nanmedian(selected[:split], axis=0)
    late = np.nanmedian(selected[split:], axis=0)
    change = np.abs(late - early)
    d = np.full(64, np.nan)
    d[stable] = np.maximum(jitter, change)
    # A single changing bin cannot dominate the spatial aggregate.
    return float(np.quantile(d[stable], 0.65)), d


@dataclass(frozen=True)
class Baseline:
    key: tuple
    center: float
    margin: float
    count: int
    held_out: float

    def limits(self, sensitivity):
        return (self.center + self.margin * .60 / sensitivity,
                self.center + self.margin / sensitivity)


def fit(points, key):
    """Conservative starter rules. These are tunable, not measured guarantees."""
    # points are spaced roughly 0.1s apart. Separate halves by one full window.
    train = np.array([v for t, v in points if t < 14.5])
    check = np.array([v for t, v in points if t >= 15.5])
    if min(len(train), len(check)) < 85:
        raise ValueError('Too few usable windows. Check the connection and try again.')
    center = float(np.median(train))
    mad = float(np.median(np.abs(train - center))) * 1.4826
    margin = max(0.015, mad * 5, float(np.quantile(train, .975)) - center + .005)
    if center > .22 or margin > .20:
        raise ValueError('Strong fluctuations during calibration. Try a quieter interval.')
    above = float(np.mean(check > center + margin))
    if above > .08 or abs(float(np.median(check)) - center) > .75 * margin:
        raise ValueError('Signal changed during calibration. Keep both devices still and retry.')
    return Baseline(key, center, margin, len(points), above)


class Detector:
    """Only new usable observations advance state."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.high = self.low = self.previous = None
        self.active = False

    def update(self, now, score, limits):
        if self.previous is not None and (now <= self.previous or now - self.previous > .35):
            self.reset()
        self.previous = now
        off, on = limits
        self.high = (self.high if self.high is not None else now) if score >= on else None
        self.low = (self.low if self.low is not None else now) if score <= off else None
        if self.high is not None and now - self.high >= .30:
            self.active = True
        if self.low is not None and now - self.low >= .80:
            self.active = False
        return 'Motion' if self.active else ('Possible' if score >= on else 'Calm')


def sensitivity_sweep(rows, baseline, current):
    """Replay the exact observed scores with independent dwell timers.

    The first 'Still' stage starts with a cleared state. Results are exploratory
    tuning aids. Repeat on a new run after choosing a setting.
    """
    results = []
    for level in sorted({.7, 1., 1.4, current}):
        limits = baseline.limits(level)
        detector = Detector()
        replay = []
        segment = None
        for name, elapsed, sample in rows:
            if segment != sample.get('segment'):
                detector.reset()
                segment = sample.get('segment')
            state = detector.update(sample['time'], sample['score'], limits)
            replay.append((name, elapsed, {'alert': state == 'Motion'}))
        summary = summarize(replay, 'alert')
        if summary:
            results.append(dict(sensitivity=level, trigger=round(limits[1], 5), phases=summary))
    return results


def summarize(rows, field):
    """Intervals are instructions, so report alert fractions, not accuracy."""
    out = {}
    for name, length in STAGES:
        if name not in ('Still', 'Walking', 'Still again'):
            continue
        samples = [(t, r[field]) for stage, t, r in rows if stage == name and r[field] is not None]
        if len(samples) < length * 5:
            return None
        hits = [t for t, flag in samples if flag]
        out[name] = {'windows': len(samples), 'alert_pct': round(100*len(hits)/len(samples), 1),
                     'first_alert_s': round(hits[0], 2) if hits else None}
    return out


class Engine:
    """One writer. Web readers copy state without running the detector."""
    def __init__(self, direct=False):
        self.direct = direct
        self.lock = threading.RLock()
        self.cal = None
        self.sensitivity = 1.
        self.detector = Detector()
        self.history = deque(maxlen=310)
        self.events = deque(maxlen=12)
        self.reports = deque(maxlen=10)
        self.job = None
        self.notice = ''
        self.reason = 'Waiting for USB' if direct else 'Waiting for GhostRadar V2'
        self.prev = self.last = self.last_good = self.score = None
        self.last_tick = None
        self.key = None
        self.last_seen = None
        self.gaps = self.missed = self.errors = self.total = self.repeats = 0
        self.diag = deque(maxlen=8)
        self.window = deque(maxlen=160)
        self.arrivals = deque(maxlen=500)
        self.state = 'Waiting'
        self.clock = 0.
        self.job_last_good = None

    def log(self, label):
        self.events.appendleft([int(time.time()*1000), label])

    def stop_job(self, text):
        self.job = None
        self.notice = text
        self.log(text)

    def cut(self, why, t, clear_cal=False, hard=False):
        # Skip brief outages. Never bridge the gap with an alert or a zero.
        # A prolonged outage or different radio context invalidates the run.
        if self.job and (hard or clear_cal or self.job_last_good is None or
                         t - self.job_last_good > MAX_INTERRUPTION):
            self.stop_job('Run interrupted. ' + why)
        if clear_cal:
            self.cal = None
            self.notice = 'Link changed. Calibrate again.'
        self.gaps += 1
        self.diag.appendleft([int(time.time()*1000), why])
        self.log(why)
        self.history.clear()
        self.window.clear()
        self.arrivals.clear()
        self.detector.reset()
        self.prev = self.last = self.last_good = self.score = None
        self.last_tick = None
        self.state = 'Waiting'
        self.reason = why
        self.clock = 0.

    def idle(self, t, reason=None, bad=False):
        with self.lock:
            self.errors += int(bad)
            if self.job and t-self.job_last_good > MAX_INTERRUPTION:
                self.stop_job('Data interrupted for over 2 s. Try again.')
            if self.last is not None and t - self.last > GAP:
                self.cut('No new frames for over 0.5 s', t)
            if reason and self.last is None:
                self.reason = reason

    def ingest(self, f, t):
        with self.lock:
            if self.job and t-self.job_last_good > MAX_INTERRUPTION:
                self.stop_job('Insufficient continuous signal. Retry the run.')
            key = f.radio
            prev = self.prev if self.direct else self.last_seen
            if self.key is not None and self.key != key:
                self.cut('Channel or bandwidth changed', t, True)
            elif prev and (f.seq < prev.seq or (prev.uptime is not None and f.uptime is not None
                                                 and f.uptime+.1 < prev.uptime)):
                self.cut('Stream restarted', t, True)
            elif prev and f.seq == prev.seq:
                self.repeats += 1
                self.idle(t)
                return
            if self.prev:
                dt = t - self.last
                if self.direct:
                    self.missed += max(0, f.seq - self.prev.seq - 1)
                    # Device time is the reference for contiguous USB samples.
                    # Host timing is separate so a stalled reader is observable.
                    device_dt = ((f.device_us - self.prev.device_us) & 0xffffffff) / 1e6
                    if device_dt <= 0 or device_dt > GAP or dt > GAP:
                        if dt > GAP and 0 < device_dt <= GAP:
                            why = 'Host delay %.2fs, device interval %.3fs' % (dt, device_dt)
                        else:
                            why = 'Device time discontinuity (%.3fs)' % device_dt
                        self.cut(why, t)
                    else:
                        self.clock += device_dt
                elif dt > GAP:
                    self.cut('V2 feed paused for %.2fs' % dt, t)
                else:
                    self.clock += dt
            self.key, self.last, self.prev = key, t, f
            self.last_seen = f
            self.total += 1
            self.arrivals.append(t)
            self.reason = ''
            v = normalize(f.amp)
            if v is None:
                self.window.clear()
                self.last_good = self.score = None
                self.detector.reset()
                self.state = 'Low signal'
                return
            now = self.clock
            self.window.append((now, v))
            while self.window and now - self.window[0][0] > WINDOW + 1e-6:
                self.window.popleft()
            if self.last_tick is not None and now - self.last_tick < PERIOD - .004:
                return
            self.last_tick = now
            enough = len(self.window) >= (20 if self.direct else 5)
            feat = features(self.window) if enough and now - self.window[0][0] >= WARM - .025 else None
            if feat is None:
                self.state = 'Warming up' if now < 1 else 'Low coverage'
                self.score = self.last_good = None
                self.detector.reset()
                return
            self.last_good = self.job_last_good = t
            score, changes = feat
            self.score = score
            calibrating = self.job and self.job['kind'] == 'baseline'
            if self.cal and not calibrating:
                new_state = self.detector.update(now, score, self.cal.limits(self.sensitivity))
                if new_state != self.state and new_state in ('Motion', 'Calm'):
                    self.log('Motion threshold sustained' if new_state == 'Motion' else 'Calm')
                self.state = new_state
            else:
                self.state = 'Calibrating' if calibrating else 'Uncalibrated'
            # Quantized per-bin changes are for display only, never scoring.
            heat = np.where(np.isfinite(changes), np.minimum(255, np.rint(changes*600)), -1)
            self.history.append([round(now, 3), round(score, 5), heat.astype(int).tolist()])
            if self.job:
                self.advance(t, f)

    def advance(self, t, frame):
        job = self.job
        elapsed = t - job['start']
        if elapsed < 0:
            return
        if job['kind'] == 'baseline':
            # Exclude countdown frames from the first scoring window.
            if elapsed >= WINDOW:
                job['rows'].append((elapsed, self.score))
            if elapsed >= CAL_SECONDS:
                try:
                    candidate = fit(job['rows'], self.key)
                except ValueError as exc:
                    self.stop_job(str(exc))
                else:
                    self.cal = candidate
                    self.stop_job('Baseline accepted. Ready for the walking test.')
                self.detector.reset()
                self.state = 'Ready' if self.cal else 'Uncalibrated'
                self.history.clear()
            return
        for name, seconds in STAGES:
            if elapsed < seconds:
                v2 = None if not frame.v2_state else frame.v2_state == 'Motion detected'
                job['rows'].append((name, elapsed, {
                    'v3': self.state == 'Motion', 'v2': v2,
                    'time':self.clock, 'score': self.score, 'segment':self.gaps}))
                return
            elapsed -= seconds
        report = {'time_ms': int(time.time()*1000), 'source': 'USB' if self.direct else 'V2 snapshots',
                  'channel': self.key[0], 'bandwidth_mhz': self.key[1],
                  'resets': self.gaps-job['resets'], 'sensitivity': self.sensitivity, 'limits': self.cal.limits(self.sensitivity),
                  'v3': summarize(job['rows'], 'v3'), 'v2': summarize(job['rows'], 'v2')}
        if report['v3'] is None:
            self.stop_job('Too few valid observations to compare. Retry the test.')
            return
        report['replay'] = sensitivity_sweep(job['rows'], self.cal, self.sensitivity)
        self.reports.appendleft(report)
        self.stop_job('Test finished. Review the alert percentages below.')

    def command(self, action, t, value=None):
        with self.lock:
            if action == 'cancel':
                if self.job:
                    self.stop_job('Run cancelled.')
                    self.detector.reset()
                return
            if self.job:
                raise ValueError('Finish or cancel the active run first.')
            if action == 'sensitivity':
                if type(value) not in (float, int) or not .5 <= value <= 2:
                    raise ValueError('Use sensitivity between 0.5 and 2.')
                self.sensitivity = float(value)
                self.detector.reset()
                self.history.clear()
                return
            if action not in ('baseline', 'trial'):
                raise ValueError('Unknown action')
            if self.last_good is None or t - self.last_good > .35:
                raise ValueError('Wait for a stable live feed.')
            if action == 'trial' and not self.cal:
                raise ValueError('Calibrate before starting a trial.')
            self.job_last_good = t
            self.job = {'kind':action, 'start': t+LEAD, 'rows':[], 'resets':self.gaps}
            self.notice = ''
            self.detector.reset()
            self.log('Calibration started' if action == 'baseline' else 'Walking test started')

    def snapshot(self, t):
        with self.lock:
            fresh = self.last is not None and t-self.last <= GAP
            f = self.prev if fresh else None
            job = None
            if self.job:
                kind = self.job['kind']
                elapsed = t - self.job['start']
                plan = [('Get ready', LEAD)] + ([('Keep still', CAL_SECONDS)]
                                                 if kind == 'baseline' else STAGES)
                left = max(0, elapsed+LEAD)
                total = sum(s for _,s in plan)
                stage, remaining = 'Finishing', 0
                for name, duration in plan:
                    if left < duration:
                        stage, remaining = name, math.ceil(duration-left)
                        break
                    left -= duration
                job = dict(kind=kind, stage=stage, remaining=remaining,
                           progress=min(1, max(0, (elapsed+LEAD)/total)))
            stamps = [x for x in self.arrivals if t-x <= 2]
            hz = None
            if len(stamps) >= 2 and stamps[-1]-stamps[0] > .3:
                hz = round((len(stamps)-1)/(stamps[-1]-stamps[0]), 1)
            return dict(source='USB' if self.direct else 'V2', fresh=fresh,
                        state=self.state if fresh else 'Waiting', reason=self.reason,
                        notice=self.notice, job=job, report=list(self.reports),
                        history=list(self.history) if fresh else [],
                        events=list(self.events), gaps=self.gaps, diag=list(self.diag),
                        errors=self.errors, missed=self.missed if self.direct else None,
                        total=self.total, repeats=self.repeats, sensitivity=self.sensitivity,
                        ready=fresh and self.last_good is not None and t-self.last_good <= .35,
                        channel=f.radio[0] if f else None, width=f.radio[1] if f else None,
                        v2=f.v2_state if f else None, rssi=f.rssi if f else None,
                        valid=int(np.isfinite(f.amp).sum()) if f else None,
                        hz=hz if fresh else None, rate=(hz if self.direct else f.rate) if f else None,
                        score=round(self.score, 5) if fresh and self.score is not None else None,
                        limits=self.cal.limits(self.sensitivity) if self.cal else None,
                        baseline=vars(self.cal) if self.cal else None)


def poll_v2(engine, stop):
    """Only contact the fixed loopback endpoint. Never follow redirects."""
    conn = http.client.HTTPConnection(HOST, V2_PORT, timeout=.45)
    try:
        while not stop.is_set():
            start = CLOCK()
            try:
                conn.request('GET', '/api/status')
                res = conn.getresponse()
                if res.status != 200:
                    raise ValueError('V2 status unavailable')
                obj = json.loads(res.read(512*1024+1))
                frame = parse_snapshot(obj)
                if frame is None:
                    engine.idle(CLOCK(), 'V2 has no fresh CSI. Check the USB cable and router.')
                else:
                    engine.ingest(frame, CLOCK())
            except (OSError, http.client.HTTPException):
                conn.close()
                engine.idle(CLOCK(), 'Start GhostRadar V2 on port 8000, then leave it running.')
            except (ValueError, TypeError, IndexError, AttributeError, KeyError, OverflowError):
                conn.close()
                engine.idle(CLOCK(), 'Unexpected /api/status format. Check the V2 snapshot fields.', True)
            stop.wait(max(0, PERIOD-(CLOCK()-start)))
    finally:
        conn.close()


def check_serial(path):
    import stat
    resolved = Path(path).resolve(strict=True)
    if not re.fullmatch(r'/dev/(ttyUSB[0-9]+|pts/[0-9]+)', str(resolved)):
        raise ValueError('Select the ESP32 ttyUSB device or its /dev/serial/by-id link.')
    if not stat.S_ISCHR(resolved.stat().st_mode):
        raise ValueError('Expected a serial device')
    # Best effort. Other users may hide their file descriptors.
    for fd in Path('/proc').glob('[0-9]*/fd/*'):
        try:
            if os.readlink(fd) == str(resolved):
                raise ValueError('The port is busy. Stop the V2 reader before using direct mode.')
        except OSError:
            continue
    return str(resolved)


def usb_reader(engine, stop, path):
    """Linux termios, no port writes. Opening USB serial may reset some boards."""
    fd = None
    previous = None
    try:
        fd = os.open(check_serial(path), os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = termios.tcgetattr(fd)
        settings = termios.tcgetattr(fd)
        settings[:6] = [0, 0, termios.CLOCAL | termios.CREAD | termios.CS8,
                        0, termios.B921600, termios.B921600]
        settings[6][termios.VMIN] = 1
        settings[6][termios.VTIME] = 0
        termios.tcsetattr(fd, termios.TCSANOW, settings)
        buf = b''
        while not stop.is_set():
            if not select.select([fd], [], [], .15)[0]:
                engine.idle(CLOCK())
                continue
            block = os.read(fd, 8192)
            if not block:
                raise OSError('Port closed')
            lines = (buf+block).split(b'\n')
            buf = lines.pop()
            if len(buf) > 2048:
                buf = b''
                engine.idle(CLOCK(), bad=True)
            for line in lines:
                if not line.startswith(b'CSI_DATA,'):
                    continue
                try:
                    frame = parse_serial(line)
                except (ValueError, OverflowError):
                    engine.idle(CLOCK(), 'Unexpected serial frame. Verify the CSV format.', True)
                else:
                    engine.ingest(frame, CLOCK())
            engine.idle(CLOCK())
    except (OSError, ValueError, termios.error) as e:
        message = str(e) if isinstance(e, ValueError) else 'USB unavailable. Check permissions and port.'
        with engine.lock:
            engine.cut(message + ' Restart V3 to retry.', CLOCK(), hard=True)
        print(message, file=sys.stderr)
    finally:
        if fd is not None:
            if previous is not None:
                try:
                    termios.tcsetattr(fd, termios.TCSANOW, previous)
                except (termios.error, OSError):
                    pass
            os.close(fd)


def make_handler(engine, port):
    token = secrets.token_hex(24)
    hosts = {f'{h}:{port}' for h in (HOST, 'localhost')}
    page = PAGE.replace('@@TOKEN@@', token).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, data):
            html = isinstance(data, bytes)
            payload = data if html else json.dumps(data, allow_nan=False, separators=(',', ':')).encode()
            compress = len(payload) > 2048 and 'gzip' in self.headers.get('Accept-Encoding','')
            if compress:
                payload = gzip.compress(payload, compresslevel=1)
            self.send_response(code)
            if compress:
                self.send_header('Content-Encoding', 'gzip')
            self.send_header('Content-Type', ('text/html' if html else 'application/json')+'; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Security-Policy', "default-src 'none'; script-src 'nonce-"+token+
                             "'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except OSError:
                pass

        def permitted(self):
            host = self.headers.get('Host')
            origin = self.headers.get('Origin')
            return host in hosts and (origin is None or origin == 'http://'+host)

        def do_GET(self):
            if not self.permitted():
                return self.reply(403, {})
            if self.path == '/':
                return self.reply(200, page)
            if self.path == '/status':
                return self.reply(200, engine.snapshot(CLOCK()))
            self.reply(404, {})

        def do_POST(self):
            if not self.permitted() or self.headers.get('X-GhostRadar') != token:
                return self.reply(403, {})
            if self.path != '/control':
                return self.reply(404, {})
            try:
                size = int(self.headers.get('Content-Length', 0))
                if not 1 <= size <= 512:
                    raise ValueError('Invalid request size')
                args = json.loads(self.rfile.read(size))
                if not isinstance(args, dict):
                    raise ValueError('Expected an object')
                engine.command(args.get('action'), CLOCK(), args.get('value'))
            except (ValueError, TypeError, OverflowError) as exc:
                return self.reply(409, {'error': str(exc)})
            self.reply(200, {'ok': True})

    return Handler


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GhostRadar · Motion lab</title>
<style>
:root {color-scheme:dark;--bg:#0b1012;--soft:#12191c;--line:#273235;--fog:#9eafb5;--ink:#edf5f4;--a:#83edc1;--warm:#ffc678;--mono:ui-monospace,"Liberation Mono",monospace}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
header{border-bottom:1px solid var(--line)}header>div,main{width:min(1240px,93%);margin:auto}
header>div,.row,.actions,.top,.key,.brand{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header>div{padding:18px 0}.brand{font-weight:700;font-size:19px;letter-spacing:-.7px;gap:9px}.brand i{height:26px;width:26px;display:block;border-radius:100%;border:1px solid var(--a);background:repeating-radial-gradient(circle,var(--a) 0 1px,transparent 1.5px 5px)}
nav{display:flex;gap:8px;margin-left:26px}nav button{border:0;background:none;color:var(--fog);font-size:14px;padding:8px 13px}
nav button[aria-pressed=true]{background:#20302e;color:var(--a)}
#link{margin-left:auto;font:13px var(--mono);color:var(--fog)}#link:before{content:"";display:inline-block;width:8px;height:8px;background:currentColor;margin-right:9px;border-radius:50%}
#link.live{color:var(--a)}main{padding:26px 0 36px}
h1,h2,p{margin:0}h1{font-size:clamp(26px,3vw,35px);letter-spacing:-1.3px;line-height:1.2;font-weight:600}h2{font-size:17px;letter-spacing:-.4px;font-weight:600}
.muted,p,small{color:var(--fog)}p{font-size:14px;margin-top:6px}small{font-size:13px}.top,.row{justify-content:space-between}
.grid{display:grid;grid-template-columns:minmax(0,1fr) 335px;gap:16px;margin-top:20px}
.card{border:1px solid var(--line);background:var(--soft);border-radius:16px;padding:21px;min-width:0}
.stack{display:grid;align-content:start;gap:16px;min-width:0}.num,#mode,output,td{font-family:var(--mono);font-variant-numeric:tabular-nums}
.num{font-size:24px;letter-spacing:-1px}#mode{font-size:12px;color:var(--fog)}.eyebrow{font:12px var(--mono);color:var(--fog);letter-spacing:1px;text-transform:uppercase}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:18px}.stat+.stat{border-left:1px solid var(--line);padding-left:18px}.stat small{display:block}
hr{border:0;border-top:1px solid var(--line);margin:18px 0}
button,select{font:600 14px system-ui;color:var(--ink);border:1px solid #36474c;border-radius:9px;background:#202b2f;padding:11px 15px;cursor:pointer}
button:hover:enabled{filter:brightness(1.15)}button:disabled{opacity:.42;cursor:default}button.primary{background:var(--a);color:#10271f;border-color:transparent}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #b3d5ff;outline-offset:3px}
.side button{width:100%;margin-top:12px}.key{gap:16px;color:var(--fog);font:12px var(--mono)}.key span:before{content:"";width:16px;display:inline-block;border-top:2px solid var(--a);margin-right:6px;vertical-align:middle}.key .th:before{border-top:2px dashed var(--warm)}
canvas{width:100%;height:213px;display:block;margin-top:14px}#heat{height:169px}.scale{display:inline-block;width:82px;height:8px;border-radius:3px;background:linear-gradient(90deg,#19272e,#246d83,#6cecc3,#ffd074)}
#state{font-size:29px;font-weight:600;letter-spacing:-1px;line-height:1.2;margin:10px 0}#state.hot{color:var(--warm)}
#stage{font-weight:600;color:var(--a);font-size:23px;letter-spacing:-.7px}#seconds{font:20px var(--mono)}
#job{padding:15px 0 0}progress,input{width:100%;accent-color:var(--a)}progress{height:9px}input{margin:12px 0}
#notice{color:var(--warm);font-size:13px}#notice:empty{display:none}#notice:not(:empty){margin-top:10px}
ol{margin:12px 0 0;padding:0;list-style:none}li{display:flex;gap:12px;font-size:13px;padding:8px 0;border-top:1px solid var(--line)}
time{color:var(--fog);font:12px/1.7 var(--mono);flex:none}
table{border-collapse:collapse;width:100%;font-size:14px}td,th{text-align:right;padding:12px 8px;border-bottom:1px solid var(--line)}th{font-size:13px;color:var(--fog);font-weight:500}th:first-child,td:first-child{text-align:left;padding-left:0}
table td:first-child{font-family:system-ui}#results,#diagnostics{margin-top:16px}.scroll{overflow-x:auto}#trials .card{margin-top:16px}
summary{cursor:pointer;color:var(--ink);font-weight:600}#foot{margin:20px 0;color:var(--fog);font:12px/1.7 var(--mono)}code{overflow-wrap:anywhere}
[hidden]{display:none!important}
@media(max-width:920px){.grid{grid-template-columns:1fr}.side{grid-template-columns:1fr 1fr}.side .card:first-child{grid-column:1/-1}}
@media(max-width:620px){.card{padding:15px}.stats{grid-template-columns:1fr 1fr}.stat:nth-child(3){padding:0;border:0}.side{grid-template-columns:1fr}nav{order:3;width:100%;margin-left:0}header>div{padding:12px 0}#link{font-size:11px}.num{font-size:22px}.key{gap:9px}main{padding-top:18px}#mode{max-width:100%}canvas{height:185px}td,th{white-space:nowrap}}
</style></head>
<body>
<header><div><div class="brand"><i></i>GhostRadar</div>
<nav><button id="monitor" aria-pressed="true">Live monitor</button><button id="runs" aria-pressed="false">Test results</button></nav>
<div id="link">Connecting</div></div></header>
<main>
<div class="top"><h1 id="heading">Motion lab</h1><div id="mode">Waiting for data</div></div>
<section id="live">
<div class="grid">
<div class="stack">
<div class="card">
<div class="stats">
<div class="stat"><small>Motion score</small><div class="num" id="score">—</div></div>
<div class="stat"><small>Trigger level</small><div class="num" id="trigger">—</div></div>
<div class="stat"><small>RSSI · dBm</small><div class="num" id="rssi">—</div></div>
<div class="stat"><small>Source · Hz</small><div class="num" id="rate">—</div></div>
</div>
<hr>
<div class="row"><h2>Signal movement</h2><div class="key"><span>Score</span><span class="th">Trigger</span></div></div>
<canvas id="trace" aria-label="Motion score and trigger level over the last 30 seconds"></canvas>
</div>
<div class="card"><div class="row"><h2>Subcarrier changes</h2><div class="key">Low <i class="scale"></i> High</div></div>
<canvas id="heat" aria-label="Time by subcarrier heatmap of normalized amplitude changes"></canvas>
<div class="row"><small id="bins">64 bins · unavailable bins are dark</small><small>Last 30 s</small></div></div>
</div>
<aside class="stack side">
<div class="card"><div class="eyebrow">Sensor state</div>
<div id="state" aria-live="polite">Waiting</div><p id="why"></p>
<div id="job" hidden><div class="row"><span id="stage"></span><span id="seconds"></span></div><progress id="bar" max="1" value="0"></progress><p id="instruction"></p>
<button id="cancel">Cancel run</button></div>
<div id="idle"><button id="baseline" class="primary" disabled>Calibrate · 30 s</button>
<button id="trial" disabled>Start walking test · 50 s</button><p>Each run starts with a 5 s countdown.</p></div>
<div id="notice" role="status"></div>
<hr>
<div class="row"><label for="sens">Sensitivity</label><output id="level">1.0×</output></div>
<input id="sens" type="range" min=".5" max="2" step=".1" value="1">
<small>Higher values trigger on smaller changes.</small>
</div>
<div class="card"><div class="row"><h2>Session log</h2><small id="gaps"></small></div><ol id="events"></ol></div>
</aside></div>
<details id="diagnostics" class="card"><summary>Connection diagnostics</summary><p id="diag"></p><ol id="issues"></ol>
<p>In V2 mode, GhostRadar samples the latest spectrum about 10 times per second. The source rate is the ESP32 rate reported by V2. Only direct USB mode reads every arriving frame and checks device timestamps.</p></details>
</section>
<section id="trials" hidden>
<div class="card"><div class="row"><h2>Still → walk → still</h2><button id="export" disabled>Export JSON</button></div>
<p>Percentages show how often the motion alert was active during each instructed phase. Brief gaps are excluded from scoring. A good run has low alerts in both still phases and higher alerts while walking. Timing is based on prompts, so these figures cannot establish accuracy.</p>
<div class="scroll"><table><thead><tr><th>Run / detector</th><th>Still</th><th>Walking</th><th>Still again</th><th>First walking alert</th><th>Resets</th></tr></thead><tbody id="rows"></tbody></table></div>
<p id="empty">Calibrate, then start a walking test on the live monitor.</p>
<p>V2 appears only when its status reports enough classified samples in all three intervals. The two detectors can run at different rates. An alert already active when walking starts counts from zero.</p>
</div>
<div class="card" id="comparison" hidden><h2>Sensitivity comparison</h2>
<p>Latest run replayed at different settings. Look for fewer alerts while still and more while walking. The replay starts with a cleared detector. Test the setting on a new walk before relying on it.</p>
<div class="scroll"><table><thead><tr><th>Sensitivity</th><th>Trigger</th><th>Still</th><th>Walking</th><th>Still again</th></tr></thead><tbody id="sweep"></tbody></table></div></div>
<div class="card"><h2>How to compare runs</h2><p>Keep the router and ESP32 in the same positions. Stay still for the first 15 seconds, walk across the Wi-Fi link for 15 seconds when prompted, then stand still again. Use the transition periods to get into position. Repeat three times before changing sensitivity.</p>
<p>Only the last ten test summaries are kept in memory. Export them before stopping V3. No raw CSI or network identifiers are included in the download.</p></div></section>
<div id="foot">LOCAL SESSION &nbsp; / &nbsp; Sensor disturbances only. Location and identity are unknown. Fans, doors and pets can also trigger alerts.</div>
</main>
<script nonce="@@TOKEN@@">
const $=id=>document.getElementById(id), put=(id,x)=>{$(id).textContent=x??'—'};
let last=null,editing=false,error='',runKey='',seen=null;
function tab(results){
 $('trials').hidden=!results;$('live').hidden=results;
 $('monitor').setAttribute('aria-pressed',String(!results));$('runs').setAttribute('aria-pressed',String(results));
 put('heading',results?'Test results':'Motion lab'); if(!results&&last)charts(last)
}
$('monitor').onclick=()=>tab(false);$('runs').onclick=()=>tab(true);
async function control(action,value){
 try{
 const r=await fetch('/control',{method:'POST',headers:{'X-GhostRadar':'@@TOKEN@@','Content-Type':'application/json'},body:JSON.stringify({action,value})});
 error=r.ok?'':(await r.json()).error;
 }catch{error='Could not reach the V3 server.'}
 put('notice',error)
}
for(const name of ['baseline','trial','cancel'])$(name).onclick=()=>control(name)
$('sens').oninput=e=>{editing=true;put('level',Number(e.target.value).toFixed(1)+'×')}
$('sens').onchange=async e=>{await control('sensitivity',Number(e.target.value));editing=false}
$('export').onclick=()=>{
 if(!last?.report.length)return;
 const blob=new Blob([JSON.stringify({format:'ghostradar-lab-3',runs:last.report},null,2)],{type:'application/json'});
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='ghostradar-trials.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)
}
function startCanvas(id){
 let c=$(id),w=c.clientWidth,h=c.clientHeight,k=Math.min(2,window.devicePixelRatio||1)
 if(c.width!==Math.round(w*k)||c.height!==Math.round(h*k)){c.width=Math.round(w*k);c.height=Math.round(h*k)}
 const g=c.getContext('2d');g.setTransform(k,0,0,k,0,0);g.clearRect(0,0,w,h);g.font='11px monospace';return [g,w,h]
}
function line(g,x,y,X,Y,color){g.beginPath();g.strokeStyle=color;g.moveTo(x,y);g.lineTo(X,Y);g.stroke()}
const colors=Array.from({length:256},(_,i)=>{
 let stops=[[25,39,46],[36,109,131],[108,236,195],[255,208,116]],j=Math.min(2,Math.floor(i/85))
 return 'rgb('+stops[j].map((v,n)=>Math.round(v+(stops[j+1][n]-v)*(i/85-j))).join(',')+')'
})
function charts(s){
 const rows=s.history,end=rows.at(-1)?.[0]||0,lim=s.limits?.[1];
 for(const id of ['trace','heat']){
 const [g,w,h]=startCanvas(id),left=41,right=w-9,b=h-24,width=right-left;
 if(width<20)continue;
 let x=t=>right+(t-end)*width/30;
 let max=Math.max(.10,lim||0,...rows.map(r=>r[1]));max=Math.ceil(max*1.1*20)/20;
 const y=v=>b-v*(b-8)/max;
 g.fillStyle='#8ea4aa';g.textAlign='right';g.lineWidth=1;
 for(let i=0;i<=4;i++){
 let yy=b-i*(b-8)/4;line(g,left,yy,right,yy,'#263438');
 g.fillText(id==='trace'?(max*i/4).toFixed(2):String(Math.min(63,i*16)),left-7,yy+3)
 }
 for(let d of [30,20,10,0]){
 let xx=x(end-d);line(g,xx,8,xx,b,'#253135');g.textAlign=d===0?'right':d===30?'left':'center';g.fillText(d?'-'+d+'s':'now',xx,h-4)
 }
 if(!rows.length){g.textAlign='center';g.fillText('Waiting for usable signal',left+width/2,b/2-10);continue}
 g.save();g.beginPath();g.rect(left,4,width,b-3);g.clip();
 if(id==='trace'){
 if(lim!=null){g.setLineDash([5,5]);line(g,left,y(lim),right,y(lim),'#ffc678');g.setLineDash([])}
 g.beginPath();rows.forEach(([t,v],i)=>{if(!i||t-rows[i-1][0]>.35)g.moveTo(x(t),y(v));else g.lineTo(x(t),y(v))});
 g.lineWidth=1.8;g.strokeStyle='#83edc1';g.stroke();
 }else{
 const bh=(b-8)/64;
 rows.forEach(([t,v,bins],i)=>{
 const xx=x(t),ww=Math.max(1,x(Math.min(t+.2,rows[i+1]?.[0]??t+.1))-xx+.5)
 bins.forEach((c,j)=>{if(c>=0){g.fillStyle=colors[c];g.fillRect(xx,b-(j+1)*bh,ww,bh+.4)}})
 })
 }
 g.restore()
 }
}
function log(id,items){
 const o=$(id),k=JSON.stringify(items);if(o.dataset.key===k)return;o.dataset.key=k;o.replaceChildren();
 if(!items.length){const p=document.createElement('p');p.textContent=id==='events'?'No events yet.':'No interruptions recorded.';o.append(p)}
 for(const [t,msg] of items){const li=document.createElement('li'),tm=document.createElement('time');tm.textContent=new Date(t).toLocaleTimeString('en-GB');li.append(tm,document.createTextNode(msg));o.append(li)}
}
function reports(runs){
 const key=JSON.stringify(runs);if(key===runKey)return;runKey=key;
 $('rows').replaceChildren();$('export').disabled=!runs.length;$('empty').hidden=!!runs.length;
 put('runs',runs.length?'Test results ('+runs.length+')':'Test results')
 $('comparison').hidden=!runs.length;$('sweep').replaceChildren();
 for(const candidate of (runs[0]?.replay||[])){
 const row=$('sweep').insertRow();
 for(const v of [candidate.sensitivity+'×'+(candidate.sensitivity===runs[0].sensitivity?' · used':''),candidate.trigger.toFixed(3),
 ...['Still','Walking','Still again'].map(n=>candidate.phases[n].alert_pct+'%')])row.insertCell().textContent=v
 }
 for(const r of runs)for(const id of ['v3','v2']){
 const result=r[id];if(!result)continue;
 const row=$('rows').insertRow(),lag=result.Walking.first_alert_s;
 for(const v of [new Date(r.time_ms).toLocaleTimeString('en-GB')+' · '+id.toUpperCase()+(id==='v3'?' / '+r.sensitivity+'×':''),...['Still','Walking','Still again'].map(n=>result[n].alert_pct+'%'),lag==null?'None':lag.toFixed(1)+' s',r.resets])row.insertCell().textContent=v
 }
}
function render(s){
 last=s;const j=s.job,live=s.fresh;$('cancel').disabled=false;
 $('link').classList.toggle('live',live);put('link',live?'Receiving':'No signal');
 put('mode',(s.source==='USB'?'Direct USB':'V2 snapshots')+(live?'  /  Ch '+s.channel+' · '+s.width+' MHz':''));
 put('state',s.state);$('state').classList.toggle('hot',s.state==='Motion');
 put('why',s.reason||(!s.ready?'Waiting for a stable window.':s.baseline?'Baseline saved in memory. Motion measures changes in the Wi-Fi link.':'Keep the space around the router and ESP32 still during calibration.'));
 put('score',s.score?.toFixed(3)); put('trigger',s.limits?.[1].toFixed(3));put('rssi',s.rssi);put('rate',s.rate?.toFixed(1));
 put('bins',s.valid==null?'Waiting for spectrum':s.valid+' / 64 bins active');
 $('job').hidden=!j;$('idle').hidden=!!j;$('sens').disabled=!!j;
 $('baseline').disabled=!s.ready;$('trial').disabled=!s.ready||!s.baseline;
 put('baseline',s.baseline?'Recalibrate · 30 s':'Calibrate · 30 s');
 if(j){put('stage',j.stage);put('seconds',j.remaining+' s');$('bar').value=j.progress;
 put('instruction',j.stage==='Walking'?'Walk across the link at a normal pace.':j.stage==='Get ready to walk'?'Move to your starting point.':j.stage==='Get ready'?'Get into position and stay still.':'Keep still. Leave the router and board in place.')}
 if(!editing){$('sens').value=s.sensitivity;put('level',s.sensitivity.toFixed(1)+'×')}
 put('notice',error||s.notice);put('gaps',s.gaps+' resets');
 put('diag','Input '+(s.hz??'—')+' Hz · '+s.total+' observations · '+s.errors+' invalid · '+(s.missed==null?s.repeats+' duplicate polls':s.missed+' missed sequence IDs')+' · V2 state '+(s.v2??'unavailable'));
 log('events',s.events.slice(0,5));log('issues',s.diag);reports(s.report);
 if(seen!==null&&s.report.length&&seen!==s.report[0].time_ms)tab(true);
 seen=s.report[0]?.time_ms??0;
 if(!$('live').hidden)charts(s)
}
async function poll(){
 try{const r=await fetch('/status',{cache:'no-store',signal:AbortSignal.timeout(1800)});if(!r.ok)throw Error();render(await r.json())}
 catch{put('link','Server offline');$('link').classList.remove('live');put('state','Offline');put('why','Restart the V3 server. Displayed graphs are frozen.');$('job').hidden=true;$('idle').hidden=false;for(const id of ['trial','baseline','sens','cancel'])$(id).disabled=true}
 finally{setTimeout(poll,document.hidden?900:200)}
}
poll()
</script></body></html>"""


def serve(args):
    if args.serial:
        try:
            check_serial(args.serial)
        except (OSError, ValueError) as e:
            sys.exit(str(e))
    engine = Engine(bool(args.serial))
    stop = threading.Event()
    reader = usb_reader if args.serial else poll_v2
    params = (engine, stop, args.serial) if args.serial else (engine, stop)
    thread = threading.Thread(target=reader, args=params, daemon=True)
    try:
        srv = ThreadingHTTPServer((HOST, args.port), make_handler(engine, args.port))
    except OSError as exc:
        sys.exit(f'Cannot open port {args.port}. Use --port 8011 or stop the previous V3 instance. {exc}')
    print(f'GhostRadar V3  http://{HOST}:{args.port}  |  Ctrl+C to stop', flush=True)
    thread.start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        thread.join(2)
        srv.server_close()


# Test-only fixtures. The live reader never uses these.
class LabTests(unittest.TestCase):
    @staticmethod
    def frame(i=1, gain=1., motion=False, stamp=None):
        a = np.full(64, 10., dtype=np.float32)
        if motion:
            a[::2] += 6 * math.sin(i*.86)
            a[1::2] -= 6 * math.sin(i*.86)
        return Frame(i, (1, 40, 64), -60, a*gain, stamp)

    @staticmethod
    def line():
        data = b','.join([b'3', b'4']*64)
        return (b'CSI_DATA,42,00:11:22:33:44:55,-60,11,1,7,1,0,1,0,1,0,0,-95,0,1,2,'
                b'2751923,0,67,0,128,1,"['+data+b']"')

    @staticmethod
    def feed(e, start, end, walking=False):
        for i in range(start, end):
            e.ingest(LabTests.frame(i, motion=walking), i/10)

    def test_serial_mask_and_scale(self):
        f = parse_serial(self.line())
        self.assertEqual(f.seq, 42)
        self.assertEqual(f.device_us, 2751923)
        self.assertTrue(np.isnan(f.amp[:2]).all())
        self.assertTrue((f.amp[2:] == 5).all())

    def test_corrupt_inputs(self):
        for old, new in [(b',128,1,', b',0,1,'), (b'[3,', b'[12_,'),
                         (b'[3,', b'[-129,'), (b'[3,', b'[128,'), (b'[3,', b'['),
                         (b',128,1,', b',128,4,')]:
            with self.assertRaises(ValueError):
                parse_serial(self.line().replace(old, new))

    def test_masked_measurements(self):
        self.assertIsNone(normalize(np.full(64, np.nan)))
        rows = [(i, np.ones(64)) for i in range(8)]
        rows[2][1][5] = np.nan
        rows[2][1][6] = 90
        self.assertEqual(features(rows)[0], 0)
        self.assertEqual(features(rows)[1][5], 0)

    def test_gain_invariance(self):
        e = Engine()
        for i in range(22):
            e.ingest(self.frame(i, 1+i%3), i/10)
        self.assertEqual(e.score, 0)

    def test_polls_never_advance_timer(self):
        e = Engine()
        self.feed(e, 0, 12)
        before = len(e.history)
        e.ingest(self.frame(11), 1.25)
        for i in range(40):
            e.snapshot(1.1+i*.01)
        self.assertEqual(len(e.history), before)
        self.assertEqual(e.total, 12)
        self.assertEqual(e.repeats, 1)
        e.idle(1.65)
        self.assertFalse(e.snapshot(1.65)['fresh'])
        self.assertFalse(e.history)
        e.ingest(self.frame(11), 1.75)
        self.assertEqual(e.total,12)
        self.assertFalse(e.snapshot(1.8)['fresh'])

    def test_reboot_and_channel(self):
        e = Engine()
        self.feed(e, 0, 10)
        e.cal = Baseline(e.key, 0., .04, 100, 0.)
        e.ingest(self.frame(0), 1.)
        self.assertIsNone(e.cal)
        f = self.frame(1)
        f.radio = (6, 20, 64)
        e.ingest(f, 1.1)
        self.assertEqual(e.gaps, 2)
        self.assertEqual(len(e.window), 1)

    def test_direct_wrap_and_delay(self):
        e = Engine(True)
        e.ingest(self.frame(0, stamp=2**32-5000), .1)
        e.ingest(self.frame(1, stamp=5000), .11)
        self.assertAlmostEqual(e.clock, .01)
        e.ingest(self.frame(4, stamp=35000), .75)
        self.assertEqual(e.missed, 2)
        self.assertIn('Host delay', e.diag[0][1])

    def test_failed_calibration_preserves_prior(self):
        e = Engine()
        self.feed(e, 0, 15)
        old = Baseline(e.key, .01, .06, 200, .02)
        e.cal = old
        e.command('baseline', 1.41)
        e.idle(4.)
        self.assertIsNone(e.job)
        self.assertIs(e.cal, old)

    def test_bad_calibration(self):
        for points in [[], [(i/10, 1.) for i in range(300)],
                       [(i/10, .02 if i < 150 else .18) for i in range(300)]]:
            with self.assertRaises(ValueError):
                fit(points, (1, 40, 64))

    def test_interrupted_hold(self):
        d = Detector()
        for t in (0, .1, .2, .31):
            d.update(t, .9, (.1, .3))
        self.assertTrue(d.active)
        for t, s in [(.41, .01), (.6, .01), (.8, .2), (1., .01), (1.25, .01), (1.45, .01)]:
            d.update(t, s, (.1, .3))
        self.assertTrue(d.active)
        for t in (1.7, 1.91):
            d.update(t, .01, (.1,.3))
        self.assertFalse(d.active)

    def test_guided_run(self):
        e = Engine()
        self.feed(e, 0, 20)
        e.command('baseline', 2.)
        self.feed(e, 20, 371)
        self.assertIsNotNone(e.cal)
        e.command('trial', 37.1)
        self.feed(e, 371, 621)
        self.feed(e, 621, 771, True)
        self.feed(e, 771, 931)
        result = e.reports[0]['v3']
        self.assertEqual(result['Still']['alert_pct'], 0.)
        self.assertGreater(result['Walking']['alert_pct'], 80.)
        self.assertEqual(result['Still again']['alert_pct'], 0.)
        self.assertIsNone(e.reports[0]['v2'])
        self.assertEqual(len(e.reports[0]['replay']), 3)
        self.assertEqual(e.reports[0]['replay'][1]['phases'], result)
        json.dumps(e.snapshot(93.1), allow_nan=False)

    def test_calibration_across_brief_outage(self):
        e = Engine()
        self.feed(e, 0, 20)
        e.command('baseline', 2.)
        self.feed(e, 20, 180)
        e.idle(18.55)
        self.assertIsNotNone(e.job)
        self.assertIsNone(e.score)
        self.feed(e, 186, 376)
        self.assertEqual(e.gaps, 1)
        self.assertIsNotNone(e.cal)
        self.assertLess(e.cal.count, 290)

    def test_comparison_uses_same_scores(self):
        baseline = Baseline((1,40,64), .01, .10, 200, .0)
        rows = []
        t = 0.
        for stage, duration in STAGES:
            for i in range(int(duration*10)):
                rows.append((stage, i/10, dict(time=t, score=.115 if stage=='Walking' else .01)))
                t += .1
        sweep = sensitivity_sweep(rows, baseline, 1.2)
        self.assertEqual([r['sensitivity'] for r in sweep], [.7, 1., 1.2, 1.4])
        self.assertEqual(sweep[0]['phases']['Walking']['alert_pct'], 0)
        self.assertGreater(sweep[-1]['phases']['Walking']['alert_pct'], 90)

    def test_no_stream(self):
        with self.assertRaises(ValueError):
            Engine().command('baseline', 0.)
        with self.assertRaises(ValueError):
            Engine().command('sensitivity', float('nan'))

    def test_snapshot_shape(self):
        obj = {'connection': {'status':'connected','has_fresh_data':True},
               'counters':{'valid_packets':40, 'packet_rate_hz':101.5},
               'radio':{'payload_len':128, 'channel':1, 'bandwidth_mhz':40,
                        'rssi':-61, 'first_word_invalid':1},
               'subcarriers':{'amplitudes':[8]*64, 'active_mask':[True]*64}}
        self.assertEqual(np.isfinite(parse_snapshot(obj).amp).sum(),62)
        obj['subcarriers']['active_mask'] = [True]*3
        with self.assertRaises(ValueError):
            parse_snapshot(obj)
        obj['connection']['has_fresh_data'] = False
        self.assertIsNone(parse_snapshot(obj))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--serial', metavar='PORT', help='read directly at 921600 baud, V2 must be stopped')
    parser.add_argument('--port', type=int, default=8010, help='loopback web port')
    parser.add_argument('--self-test', action='store_true', help='run offline tests, never opens hardware')
    args = parser.parse_args()
    if args.self_test:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
    elif not 1024 <= args.port <= 65535 or args.port == V2_PORT:
        parser.error('Use an unprivileged port other than 8000.')
    else:
        serve(args)
