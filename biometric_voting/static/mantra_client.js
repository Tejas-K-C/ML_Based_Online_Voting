/**
 * static/mantra_client.js
 * Client-side integration for Mantra MFS110 Optical Fingerprint Scanners.
 * Supports direct UIDAI RD Service communication (ports 11100-11105),
 * Mantra Client Service (port 8004), and Flask backend proxy fallback.
 */

class MantraScanner {
  constructor(options = {}) {
    this.statusBadgeEl = options.statusBadgeEl || null;
    this.previewEl = options.previewEl || null;
    this.hiddenInputEl = options.hiddenInputEl || null;
    this.actionType = options.actionType || 'register'; // 'register' or 'authenticate'
    this.onCaptureSuccess = options.onCaptureSuccess || null;
    this.onDuplicateDetected = options.onDuplicateDetected || null;
    this.activePort = null;
    this.isReady = false;
    this.subjectId = 1;
    this.fingerId = 1;
  }

  setFingerId(id) {
    this.fingerId = id;
  }

  setSubjectId(id) {
    this.subjectId = parseInt(id, 10) || 1;
  }

  /**
   * Checks hardware presence and local RD Service status via backend API.
   */
  async checkDeviceStatus() {
    try {
      const res = await fetch('/api/mantra/status');
      const data = await res.json();
      return data;
    } catch (err) {
      console.warn('[MANTRA] Failed to fetch device status:', err);
      return {
        connected: false,
        ready: false,
        message: 'Could not communicate with local device API.'
      };
    }
  }

  /**
   * Probes localhost ports 11100-11105 to find active UIDAI RD Service port.
   */
  async discoverRdPort() {
    const ports = [11100, 11101, 11102, 11103, 11104, 11105];
    for (const port of ports) {
      try {
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 800);
        const res = await fetch(`http://127.0.0.1:${port}/`, {
          method: 'RDSERVICE',
          signal: controller.signal
        });
        clearTimeout(timeoutId);
        if (res.ok || res.status === 200 || res.status === 405) {
          this.activePort = port;
          return port;
        }
      } catch (e) {
        // Continue probing next port
      }
    }
    return null;
  }

  /**
   * Captures fingerprint from Mantra scanner.
   * Tries local RD Service first; falls back to backend capture proxy.
   */
  async capture(fingerId = null, claimedAadhaar = null, subjectId = null) {
    const activeFingerId = (fingerId !== null && fingerId !== undefined) ? fingerId : (this.fingerId || 1);
    const aadhaarInput = document.getElementById('aadhaar');
    const activeAadhaar = claimedAadhaar || (aadhaarInput ? aadhaarInput.value.trim() : null);
    const subjectSelect = document.getElementById('mantraSubjectSelect');
    const activeSubjectId = (subjectId !== null && subjectId !== undefined)
      ? (parseInt(subjectId, 10) || 1)
      : (subjectSelect ? (parseInt(subjectSelect.value, 10) || 1) : (this.subjectId || 1));

    // 1. Check device status from backend first
    const status = await this.checkDeviceStatus();

    // If device is not installed / ready, check if backend or local service can capture
    let captureResult = null;

    // Try direct browser RD Service call if port is found
    const rdPort = status && status.service_type === 'client'
      ? null
      : await this.discoverRdPort();
    if (rdPort) {
      try {
        const pidOpts = `<PidOptions ver="1.0"><Opts fCount="1" fType="0" iCount="0" pCount="0" format="0" pidVer="2.0" timeout="15000" env="P"/></PidOptions>`;
        const resp = await fetch(`http://127.0.0.1:${rdPort}/rd/capture`, {
          method: 'CAPTURE',
          headers: { 'Content-Type': 'text/xml' },
          body: pidOpts
        });
        const xmlText = await resp.text();

        // Send XML to backend for parsing and duplicate checking
        const procRes = await fetch('/api/mantra/process-pid', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            pid_xml: xmlText,
            action_type: this.actionType,
            finger_id: activeFingerId,
            claimed_aadhaar: activeAadhaar,
            subject_id: activeSubjectId
          })
        });
        const contentType = procRes.headers.get('content-type') || '';
        if (contentType.includes('application/json')) {
          captureResult = await procRes.json();
          if (
            procRes.status >= 400 &&
            /encrypted biometric data/i.test(captureResult.message || '')
          ) {
            // RD Service returns encrypted PID data. Retry via the backend, which
            // prefers the bitmap-capable Mantra Client Service when available.
            captureResult = null;
          }
        }
      } catch (err) {
        console.warn('[MANTRA] Direct RD capture failed, falling back to backend:', err);
      }
    }

    // If direct capture couldn't be attempted or had network failure, use backend capture proxy
    if (!captureResult) {
      try {
        const res = await fetch('/api/mantra/capture', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            action_type: this.actionType,
            finger_id: activeFingerId,
            claimed_aadhaar: activeAadhaar,
            subject_id: activeSubjectId
          })
        });
        const contentType = res.headers.get('content-type') || '';
        if (contentType.includes('application/json')) {
          captureResult = await res.json();
        } else {
          return {
            success: false,
            message: (status && status.message) || 'Mantra hardware service is offline or not responding.',
            driverDownloadInfo: status && status.driver_download_info,
            rawStatus: status
          };
        }
      } catch (err) {
        return {
          success: false,
          message: (status && status.message) || ('Failed to communicate with Mantra capture service: ' + err.message),
          driverDownloadInfo: status && status.driver_download_info,
          rawStatus: status
        };
      }
    }

    if (captureResult && captureResult.status === 'success') {
      const imgData = captureResult.image_data;
      if (this.hiddenInputEl) {
        this.hiddenInputEl.value = imgData;
      }
      const nmInput = document.getElementById('fpNmPoints');
      if (nmInput && captureResult.nm_points) {
        nmInput.value = captureResult.nm_points;
      }
      const qInput = document.getElementById('fpQScore');
      if (qInput && captureResult.q_score) {
        qInput.value = captureResult.q_score;
      }
      if (this.onCaptureSuccess) {
        this.onCaptureSuccess(captureResult);
      }
      return {
        success: true,
        imageData: imgData,
        nmPoints: captureResult.nm_points,
        qScore: captureResult.q_score,
        isDuplicate: captureResult.is_duplicate,
        duplicateInfo: captureResult.duplicate_info,
        message: captureResult.message
      };
    } else {
      return {
        success: false,
        message: (captureResult && captureResult.message) || status.message,
        driverDownloadInfo: (captureResult && captureResult.driver_download_info) || status.driver_download_info,
        rawStatus: status
      };
    }
  }
}

window.MantraScanner = MantraScanner;
