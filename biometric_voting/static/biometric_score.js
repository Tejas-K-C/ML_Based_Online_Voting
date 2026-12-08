/**
 * Live per-modality match meters for the biometric capture cards.
 *
 * Each page constructs a scorer with its mode ("register" or "authenticate").
 * After a capture succeeds the page calls `.face()`, `.fingerprint()`, or
 * `.voice(blob)`, and the matching card fills in with the percentage returned
 * by `/api/biometric/score`.
 */
(function (global) {
  'use strict';

  function byId(id) {
    return id ? document.getElementById(id) : null;
  }

  class BiometricScorer {
    constructor(options = {}) {
      this.mode = options.mode || 'authenticate';
      this.aadhaarInputId = options.aadhaarInputId || 'aadhaar';
      this.faceInputId = options.faceInputId || 'faceImageData';
      this.fingerprintInputId = options.fingerprintInputId || 'fpImageData';
    }

    async face() {
      const input = byId(this.faceInputId);
      if (!input || !input.value) return null;
      return this._run('face', { face_image_data: input.value });
    }

    async fingerprint() {
      const input = byId(this.fingerprintInputId);
      if (!input || !input.value) return null;

      const fields = { fingerprint_image_data: input.value };
      const nmPoints = byId('fpNmPoints');
      const qScore = byId('fpQScore');
      if (nmPoints && nmPoints.value) fields.fingerprint_nm_points = nmPoints.value;
      if (qScore && qScore.value) fields.fingerprint_q_score = qScore.value;

      return this._run('fingerprint', fields);
    }

    async voice(blob) {
      if (!blob) return null;
      return this._run('voice', {}, blob);
    }

    /** Clears every meter, e.g. when the Aadhaar identity changes. */
    reset() {
      ['face', 'voice', 'fingerprint'].forEach((modality) => {
        const box = byId(modality + 'Match');
        if (!box) return;
        box.hidden = true;
        box.className = 'bio-match';
        const value = byId(modality + 'MatchValue');
        if (value) value.textContent = '—';
        const bar = byId(modality + 'MatchBar');
        if (bar) bar.style.width = '0%';
        const note = byId(modality + 'MatchNote');
        if (note) note.textContent = '';
      });
    }

    async _run(modality, fields, voiceBlob) {
      const aadhaarInput = byId(this.aadhaarInputId);
      const aadhaar = aadhaarInput ? aadhaarInput.value.trim() : '';

      this._render(modality, {
        state: 'pending',
        score: null,
        message: this.mode === 'register'
          ? 'Comparing against enrolled voters…'
          : 'Comparing against your enrolment…'
      });

      const form = new FormData();
      form.append('modality', modality);
      form.append('mode', this.mode);
      if (aadhaar) form.append('aadhaar', aadhaar);
      Object.keys(fields).forEach((key) => form.append(key, fields[key]));
      if (voiceBlob) form.append('voice_audio', voiceBlob, 'voice_score.wav');

      try {
        const response = await fetch('/api/biometric/score', {
          method: 'POST',
          body: form
        });
        const data = await response.json().catch(() => ({}));

        if (!response.ok || data.status !== 'ok') {
          this._render(modality, {
            state: 'fail',
            score: null,
            message: data.message || 'Could not score this capture.'
          });
          return data;
        }

        this._render(modality, data);
        return data;
      } catch (error) {
        this._render(modality, {
          state: 'fail',
          score: null,
          message: 'Could not reach the scoring service.'
        });
        return null;
      }
    }

    _render(modality, result) {
      const box = byId(modality + 'Match');
      if (!box) return;

      const hasScore = result.score !== null && result.score !== undefined;
      let state = result.state;
      if (!state) {
        if (!hasScore) {
          state = 'neutral';
        } else if (result.mode === 'register') {
          // Registration has no enrolled template: green would imply the
          // percentage itself is good, so use a neutral "clear" colour.
          state = result.passed ? 'clear' : 'fail';
        } else {
          state = result.passed ? 'pass' : 'fail';
        }
      }

      box.hidden = false;
      box.className = 'bio-match ' + state;

      const value = byId(modality + 'MatchValue');
      if (value) {
        value.textContent = hasScore
          ? Number(result.score).toFixed(1) + '%'
          : '—';
      }

      const bar = byId(modality + 'MatchBar');
      if (bar) {
        const width = hasScore
          ? Math.max(0, Math.min(100, Number(result.score)))
          : 0;
        bar.style.width = width + '%';
      }

      const note = byId(modality + 'MatchNote');
      if (note) note.textContent = result.message || '';
    }
  }

  global.SecureVote = global.SecureVote || {};
  global.SecureVote.BiometricScorer = BiometricScorer;
})(window);
