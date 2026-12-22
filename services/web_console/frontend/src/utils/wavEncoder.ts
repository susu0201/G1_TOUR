/**
 * Decode browser MediaRecorder audio blobs (webm/ogg/mp4) into 16 kHz mono PCM16 WAV
 * so SenseVoice ASR receives a clean standard RIFF/WAVE file.
 */
export async function blobToWav16k(blob: Blob): Promise<Blob> {
  if (blob.type === 'audio/wav' || blob.type === 'audio/wave') {
    return blob;
  }
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!AudioCtx) {
    return blob;
  }

  let ctx: AudioContext | null = null;
  try {
    ctx = new AudioCtx();
    const arrayBuf = await blob.arrayBuffer();
    const audioBuf = await ctx.decodeAudioData(arrayBuf.slice(0));

    // Downmix to mono
    const numChannels = audioBuf.numberOfChannels;
    const length = audioBuf.length;
    const mono = new Float32Array(length);
    for (let ch = 0; ch < numChannels; ch++) {
      const data = audioBuf.getChannelData(ch);
      for (let i = 0; i < length; i++) {
        mono[i] += data[i] / numChannels;
      }
    }

    // Linear resample to 16000 Hz
    const targetRate = 16000;
    let resampled: Float32Array;
    if (audioBuf.sampleRate === targetRate) {
      resampled = mono;
    } else {
      const ratio = audioBuf.sampleRate / targetRate;
      const outLen = Math.max(1, Math.round(length / ratio));
      resampled = new Float32Array(outLen);
      for (let i = 0; i < outLen; i++) {
        const srcIdx = i * ratio;
        const idx0 = Math.floor(srcIdx);
        const idx1 = Math.min(length - 1, idx0 + 1);
        const frac = srcIdx - idx0;
        resampled[i] = mono[idx0] * (1 - frac) + mono[idx1] * frac;
      }
    }

    // Encode PCM16 + 44-byte RIFF/WAVE header
    const pcmBytes = resampled.length * 2;
    const wavBuf = new ArrayBuffer(44 + pcmBytes);
    const view = new DataView(wavBuf);

    const writeStr = (offset: number, s: string) => {
      for (let i = 0; i < s.length; i++) {
        view.setUint8(offset + i, s.charCodeAt(i));
      }
    };

    writeStr(0, 'RIFF');
    view.setUint32(4, 36 + pcmBytes, true);
    writeStr(8, 'WAVE');
    writeStr(12, 'fmt ');
    view.setUint32(16, 16, true); // PCM chunk size
    view.setUint16(20, 1, true); // PCM format
    view.setUint16(22, 1, true); // mono
    view.setUint32(24, targetRate, true);
    view.setUint32(28, targetRate * 2, true); // byte rate
    view.setUint16(32, 2, true); // block align
    view.setUint16(34, 16, true); // bits per sample
    writeStr(36, 'data');
    view.setUint32(40, pcmBytes, true);

    let offset = 44;
    for (let i = 0; i < resampled.length; i++) {
      const clamped = Math.max(-1, Math.min(1, resampled[i]));
      view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
      offset += 2;
    }

    return new Blob([wavBuf], { type: 'audio/wav' });
  } catch {
    return blob;
  } finally {
    if (ctx) {
      void ctx.close().catch(() => {});
    }
  }
}
