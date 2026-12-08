/**
 * Shared browser capture helpers for the registration and authentication pages.
 *
 * Provides camera, microphone, and Mantra scanner widgets. Pages instantiate the
 * widgets with their own element IDs and copy, then bind buttons to `.start()`,
 * `.capture()`, or `.record()`.
 */
(function (global) {
  'use strict';

  function byId(id) {
    return id ? document.getElementById(id) : null;
  }

  function setStatus(element, message, variant) {
    if (!element) return;
    element.textContent = message;
    element.className = variant ? `bio-feedback-text ${variant}` : 'bio-feedback-text';
  }

  function setBadge(element, message, variant) {
    if (!element) return;
    element.className = variant ? `bio-badge ${variant}` : 'bio-badge';
    element.textContent = message;
  }

  class CameraCapture {
    constructor(options = {}) {
      this.video = byId(options.videoId || 'faceVideo');
      this.canvas = byId(options.canvasId || 'faceCanvas');
      this.placeholder = byId(options.placeholderId || 'cameraPlaceholder');
      this.reticle = byId(options.reticleId || 'faceReticle');
      this.hiddenInput = byId(options.hiddenInputId || 'faceImageData');
      this.card = byId(options.cardId || 'faceCard');
      this.badge = byId(options.badgeId || 'faceBadge');
      this.status = byId(options.statusId || 'faceStatus');
      this.captureButton = byId(options.captureButtonId || 'captureFaceBtn');
      this.startMessage = options.startMessage || 'Face centered. Capture when ready.';
      this.errorMessage = options.errorMessage || 'Webcam access denied.';
      this.captureMessage = options.captureMessage || '✓ Facial snapshot captured!';
      this.captureBadge = options.captureBadge || '✓ Captured';
      this.stream = null;
      this.captured = false;
    }

    async start() {
      try {
        this.stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }
        });
        this.video.srcObject = this.stream;
        if (this.placeholder) this.placeholder.style.display = 'none';
        if (this.captureButton) this.captureButton.disabled = false;
        if (this.reticle) this.reticle.classList.add('detected');
        setStatus(this.status, this.startMessage, 'warn');
      } catch (error) {
        setStatus(this.status, this.errorMessage, 'error');
      }
    }

    capture() {
      if (!this.stream || !this.video || !this.canvas) return false;

      this.canvas.width = this.video.videoWidth || 640;
      this.canvas.height = this.video.videoHeight || 480;
      const context = this.canvas.getContext('2d');
      // Mirror the canvas capture to match the mirrored video preview.
      context.translate(this.canvas.width, 0);
      context.scale(-1, 1);
      context.drawImage(this.video, 0, 0, this.canvas.width, this.canvas.height);

      const dataUrl = this.canvas.toDataURL('image/jpeg', 0.92);
      if (this.hiddenInput) this.hiddenInput.value = dataUrl;
      this.captured = true;

      if (this.card) this.card.classList.add('verified');
      setBadge(this.badge, this.captureBadge, 'pass');
      setStatus(this.status, this.captureMessage, 'success');
      return true;
    }

    stop() {
      if (!this.stream) return;
      this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
    }
  }

  class VoiceRecorder {
    constructor(options = {}) {
      this.button = byId(options.buttonId || 'recordVoiceBtn');
      this.status = byId(options.statusId || 'voiceStatus');
      this.badge = byId(options.badgeId || 'voiceBadge');
      this.prompt = byId(options.promptId || 'voicePromptText');
      this.card = byId(options.cardId || 'voiceCard');
      this.inputDevice = byId(options.inputDeviceId || 'voiceInputDevice');
      this.refreshInputButton = byId(options.refreshInputButtonId || 'refreshVoiceInputsBtn');
      this.seconds = options.seconds || 3;
      this.badgeRecording = options.badgeRecording || 'Recording';
      this.recordingPrompt = options.recordingPrompt || '🔴 SPEAK NOW';
      this.tickMessage = options.tickMessage || ((remaining) => `Recording... ${remaining}s remaining`);
      this.successMessage = options.successMessage || '✓ Voice sample captured!';
      this.successPrompt = options.successPrompt || '✓ Voice sample captured.';
      this.errorMessage = options.errorMessage || 'Microphone permission denied.';
      this.onComplete = options.onComplete || null;
      this.recording = false;
      this.blob = null;
      this.captureDiagnostics = null;
      this.refreshInputDevices();
      if (this.refreshInputButton) {
        this.refreshInputButton.addEventListener('click', () => this.refreshInputDevices());
      }
      if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
        navigator.mediaDevices.addEventListener('devicechange', () => this.refreshInputDevices());
      }
    }

    async refreshInputDevices() {
      if (!this.inputDevice || !navigator.mediaDevices
        || !navigator.mediaDevices.enumerateDevices) return;
      try {
        const selectedId = this.inputDevice.value;
        const devices = (await navigator.mediaDevices.enumerateDevices())
          .filter((device) => device.kind === 'audioinput');
        this.inputDevice.replaceChildren(new Option('System default microphone', ''));
        devices.forEach((device, index) => {
          if (!device.deviceId || device.deviceId === 'default') return;
          const label = device.label || `Microphone ${index + 1}`;
          this.inputDevice.add(new Option(label, device.deviceId));
        });
        if (selectedId && Array.from(this.inputDevice.options).some(
          (option) => option.value === selectedId
        )) {
          this.inputDevice.value = selectedId;
        }
        if (devices.some((device) => !device.label)) {
          setStatus(
            this.status,
            'Microphone names are hidden until browser access is granted. Select the input after allowing access, then refresh.',
            'warn'
          );
        }
      } catch (error) {
        setStatus(
          this.status,
          `Could not list microphone inputs: ${error.message || 'unknown error'}`,
          'error'
        );
      }
    }

    async record() {
      if (this.recording) return;

      this.recording = true;
      this.blob = null;
      this.captureDiagnostics = null;
      let stream = null;
      let audioContext = null;
      try {
        if (navigator.permissions && navigator.permissions.query) {
          let microphonePermission = null;
          try {
            microphonePermission = await navigator.permissions.query({
              name: 'microphone'
            });
          } catch (error) {
            if (!error || error.name !== 'TypeError') throw error;
          }
          if (microphonePermission && microphonePermission.state === 'denied') {
            const error = new Error('Microphone access is blocked for this site.');
            error.name = 'NotAllowedError';
            throw error;
          }
        }

        const AudioContext = global.AudioContext || global.webkitAudioContext;
        if (!AudioContext) {
          throw new Error('This browser does not support audio recording.');
        }

        audioContext = new AudioContext();
        if (audioContext.state === 'suspended') {
          await audioContext.resume();
        }

        const selectedDeviceId = this.inputDevice ? this.inputDevice.value : '';
        const audioConstraints = {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false
        };
        if (selectedDeviceId) {
          audioConstraints.deviceId = { exact: selectedDeviceId };
        }
        stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
        const source = audioContext.createMediaStreamSource(stream);
        const processor = audioContext.createScriptProcessor(2048, 1, 1);
        const chunks = [];

        const selectedTrack = stream.getAudioTracks()[0];
        const selectedInputName = selectedTrack
          ? selectedTrack.label || 'selected microphone'
          : 'unknown microphone';
        let liveRms = 0;
        let livePeak = 0;
        let lastMeterUpdate = 0;
        processor.onaudioprocess = (event) => {
          const input = event.inputBuffer.getChannelData(0);
          chunks.push(new Float32Array(input));
          let sumSquares = 0;
          let peak = 0;
          for (let index = 0; index < input.length; index += 1) {
            const sample = input[index];
            sumSquares += sample * sample;
            peak = Math.max(peak, Math.abs(sample));
          }
          liveRms = input.length ? Math.sqrt(sumSquares / input.length) : 0;
          livePeak = peak;
          const now = Date.now();
          if (now - lastMeterUpdate >= 250) {
            lastMeterUpdate = now;
            setStatus(
              this.status,
              `Listening to ${selectedInputName}: live RMS ${liveRms.toFixed(5)}, peak ${livePeak.toFixed(5)}`,
              livePeak > 0.001 ? 'success' : 'warn'
            );
          }
        };
        source.connect(processor);
        processor.connect(audioContext.destination);
        const trackSettings = selectedTrack && selectedTrack.getSettings
          ? selectedTrack.getSettings()
          : {};
        const trackDetails = `Input ${selectedInputName}; track muted: `
          + `${selectedTrack ? selectedTrack.muted : 'unknown'}; enabled: `
          + `${selectedTrack ? selectedTrack.enabled : 'unknown'}; device rate: `
          + `${trackSettings.sampleRate || 'unknown'} Hz`;

        this.button.classList.add('recording');
        this.button.classList.remove('recorded');
        setBadge(this.badge, this.badgeRecording, 'ready');
        if (this.prompt) this.prompt.innerHTML = this.recordingPrompt;

        let secondsLeft = this.seconds;
        const countdown = setInterval(() => {
          secondsLeft -= 1;
          if (secondsLeft > 0) {
            setStatus(this.status, this.tickMessage(secondsLeft), null);
            return;
          }

          clearInterval(countdown);
          processor.disconnect();
          source.disconnect();
          stream.getTracks().forEach((track) => track.stop());
          const sampleRate = audioContext.sampleRate;
          audioContext.close().catch(() => {});

          const samples = flattenArray(chunks);
          const sumSquares = samples.reduce((sum, sample) => sum + sample * sample, 0);
          const rms = samples.length ? Math.sqrt(sumSquares / samples.length) : 0;
          const peak = samples.length
            ? samples.reduce((maximum, sample) => Math.max(maximum, Math.abs(sample)), 0)
            : 0;
          this.captureDiagnostics = {
            samples: samples.length,
            sampleRate,
            durationSeconds: samples.length / sampleRate,
            rms,
            peak,
            inputDevice: selectedInputName
          };
          if (samples.length < sampleRate * 0.6) {
            this.recording = false;
            this.button.classList.remove('recording');
            this.button.classList.remove('recorded');
            if (this.card) this.card.classList.remove('verified');
            setBadge(this.badge, 'No audio captured', 'fail');
            setStatus(
              this.status,
              'No microphone audio was captured. Allow microphone access and try again.',
              'error'
            );
            return;
          }

          if (rms < 0.001) {
            this.recording = false;
            this.button.classList.remove('recording');
            this.button.classList.remove('recorded');
            if (this.card) this.card.classList.remove('verified');
            setBadge(this.badge, 'No microphone signal', 'fail');
            setStatus(
              this.status,
              `No signal from ${selectedInputName} (RMS ${rms.toFixed(6)}, peak ${peak.toFixed(6)}). ${trackDetails}. Check that this microphone is enabled and unmuted in Windows Sound settings.`,
              'error'
            );
            return;
          }

          this.blob = encodeWAV(samples, sampleRate);
          this.recording = false;
          this.button.classList.remove('recording');
          this.button.classList.add('recorded');
          if (this.card) this.card.classList.add('verified');
          setBadge(this.badge, '✓ Recorded', 'pass');
          const detail = `Input: ${selectedInputName}. `
            + `Captured ${this.captureDiagnostics.durationSeconds.toFixed(2)}s `
            + `at ${sampleRate} Hz; RMS ${rms.toFixed(6)}, peak ${peak.toFixed(6)}.`
            + ` ${trackDetails}.`;
          setStatus(this.status, `${this.successMessage} ${detail}`, 'success');
          if (this.prompt) this.prompt.textContent = this.successPrompt;
          if (this.onComplete) this.onComplete(this.blob, this.captureDiagnostics);
        }, 1000);
      } catch (error) {
        this.recording = false;
        this.button.classList.remove('recording');
        if (stream) stream.getTracks().forEach((track) => track.stop());
        if (audioContext && audioContext.state !== 'closed') {
          audioContext.close().catch(() => {});
        }
        let message = error && error.message ? error.message : this.errorMessage;
        if (error && ['NotAllowedError', 'SecurityError'].includes(error.name)) {
          message = 'Microphone access is blocked for this site. Allow microphone access in the browser site settings, reload the page, and try again.';
        } else if (error && error.name === 'NotFoundError') {
          message = 'No microphone was found. Connect or enable a microphone, then try again.';
        } else if (error && error.name === 'NotReadableError') {
          message = 'The microphone could not be opened. Check that it is enabled and not in use by another application, then try again.';
        }
        setStatus(
          this.status,
          message,
          'error'
        );
      }
    }
  }

  class MantraCapture {
    constructor(scanner, options = {}) {
      this.scanner = scanner;
      this.button = byId(options.buttonId || 'mantraScanBtn');
      this.window = byId(options.windowId || 'fpSensorWindow');
      this.status = byId(options.statusId || 'fpStatus');
      this.badge = byId(options.badgeId || 'fpBadge');
      this.preview = byId(options.previewId || 'fpPreviewImg');
      this.placeholder = byId(options.placeholderId || 'fpPlaceholder');
      this.aadhaarInput = byId(options.aadhaarInputId || 'aadhaar');
      this.card = byId(options.cardId || 'fpCard');
      this.fingerId = options.fingerId === undefined ? null : options.fingerId;
      this.idleButtonText = options.idleButtonText || '🔴 Scan Fingerprint';
      this.waitingButtonText = options.waitingButtonText || '⏳ Waiting for Finger...';
      this.waitingMessage = options.waitingMessage || 'Place your finger on the sensor...';
      this.successMessage = options.successMessage || '✓ Fingerprint captured!';
      this.successBadge = options.successBadge || '✓ Captured';
      this.captured = false;
    }

    async scan() {
      const aadhaar = this.aadhaarInput ? this.aadhaarInput.value.trim() : '';
      if (!aadhaar || aadhaar.length !== 12 || !/^\d{12}$/.test(aadhaar)) {
        setStatus(
          this.status,
          '⚠️ Please enter your 12-digit Aadhaar number first before scanning fingerprint.',
          'error'
        );
        if (this.aadhaarInput) this.aadhaarInput.focus();
        return null;
      }

      this.button.disabled = true;
      this.button.textContent = this.waitingButtonText;
      if (this.window) this.window.className = 'mantra-sensor-window scanning';
      setStatus(this.status, this.waitingMessage, 'warn');

      try {
        const result = await this.scanner.capture(this.fingerId, aadhaar);
        if (result && result.success) {
          this.captured = true;
          if (this.placeholder) this.placeholder.style.display = 'none';
          if (this.preview) {
            this.preview.style.display = 'block';
            this.preview.src = result.imageData;
          }

          if (result.isDuplicate) {
            if (this.card) this.card.classList.remove('verified');
            if (this.window) this.window.className = 'mantra-sensor-window error';
            setBadge(this.badge, '⚠️ Duplicate', 'fail');
            setStatus(this.status, result.message || 'Biometric duplicate detected! This fingerprint is already registered.', 'error');
            return result;
          }

          if (this.card) this.card.classList.add('verified');
          if (this.window) this.window.className = 'mantra-sensor-window success';
          setBadge(this.badge, this.successBadge, 'pass');
          setStatus(this.status, result.message || this.successMessage, 'success');
        } else {
          if (this.window) this.window.className = 'mantra-sensor-window';
          setStatus(this.status, (result && result.message) || 'Capture failed. Please try again.', 'error');
        }
        return result;
      } catch (error) {
        if (this.window) this.window.className = 'mantra-sensor-window';
        setStatus(this.status, `Error communicating with Mantra scanner: ${error.message}`, 'error');
        return null;
      } finally {
        this.button.disabled = false;
        this.button.textContent = this.idleButtonText;
      }
    }

    setFingerId(id) {
      this.fingerId = id;
      if (this.scanner) {
        this.scanner.fingerId = id;
      }
    }

    setSubjectId(id) {
      if (this.scanner && this.scanner.setSubjectId) {
        this.scanner.setSubjectId(id);
      }
    }
  }

  function flattenArray(channels) {
    const length = channels.reduce((total, channel) => total + channel.length, 0);
    const merged = new Float32Array(length);
    let offset = 0;
    channels.forEach((channel) => {
      merged.set(channel, offset);
      offset += channel.length;
    });
    return merged;
  }

  function encodeWAV(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);

    function writeString(target, offset, text) {
      for (let index = 0; index < text.length; index += 1) {
        target.setUint8(offset + index, text.charCodeAt(index));
      }
    }

    writeString(view, 0, 'RIFF');
    view.setUint32(4, 36 + samples.length * 2, true);
    writeString(view, 8, 'WAVE');
    writeString(view, 12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // Mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeString(view, 36, 'data');
    view.setUint32(40, samples.length * 2, true);

    let offset = 44;
    for (let index = 0; index < samples.length; index += 1, offset += 2) {
      const sample = Math.max(-1, Math.min(1, samples[index]));
      view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
    }
    return new Blob([view], { type: 'audio/wav' });
  }

  global.SecureVote = global.SecureVote || {};
  Object.assign(global.SecureVote, {
    CameraCapture,
    VoiceRecorder,
    MantraCapture,
    encodeWAV,
    flattenArray
  });
})(window);
