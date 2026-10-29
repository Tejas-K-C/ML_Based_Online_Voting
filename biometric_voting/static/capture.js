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
    }

    async record() {
      if (this.recording) return;

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: true, noiseSuppression: true }
        });
        const AudioContext = global.AudioContext || global.webkitAudioContext;
        const audioContext = new AudioContext();
        const source = audioContext.createMediaStreamSource(stream);
        const processor = audioContext.createScriptProcessor(2048, 1, 1);
        const chunks = [];

        processor.onaudioprocess = (event) => {
          chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
        };
        source.connect(processor);
        processor.connect(audioContext.destination);

        this.recording = true;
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

          this.blob = encodeWAV(flattenArray(chunks), sampleRate);
          this.recording = false;
          this.button.classList.remove('recording');
          this.button.classList.add('recorded');
          if (this.card) this.card.classList.add('verified');
          setBadge(this.badge, '✓ Recorded', 'pass');
          setStatus(this.status, this.successMessage, 'success');
          if (this.prompt) this.prompt.textContent = this.successPrompt;
          if (this.onComplete) this.onComplete(this.blob);
        }, 1000);
      } catch (error) {
        this.recording = false;
        setStatus(this.status, this.errorMessage, 'error');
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
          if (this.card) this.card.classList.add('verified');
          if (this.window) this.window.className = 'mantra-sensor-window success';
          if (this.placeholder) this.placeholder.style.display = 'none';
          if (this.preview) {
            this.preview.style.display = 'block';
            this.preview.src = result.imageData;
          }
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
