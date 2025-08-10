// audio.js — Clinical-strict /s/ detector (v2)
// API unchanged: export class AudioSDetector { start(), stop(), step() -> {state, moving} }
//
// Enhancements vs v1:
// - Tougher thresholds for /s/ (higher centroid & rolloff, stronger 7–9 kHz dominance)
// - Explicit anti-/ʃ/ and anti-/f/ rules
// - New features: spectral slope (tilt), high-band kurtosis ("peakiness"), peak-bin dominance
// - Narrow notch penalty around 3–4.5 kHz to further suppress /ʃ/
// - Optional per-session calibration hook remains

// ===== Tunable constants =====
const HP_FREQ_HZ = 3000;        // tougher high-pass to suppress vowels & /f/ low bands
const FFT_SIZE = 4096;
const SMOOTHING = 0.05;

const HI_CORE_BAND   = [7500, 9000];  // core of /s/
const HI_SUPER_BAND  = [9000,11000];  // very-high harmonics (if mic captures)
const HI_AUX_BAND    = [5500, 7500];
const MID_SH_BAND    = [3000, 4500];  // typical /ʃ/
const LOW_F_BAND     = [1000, 2500];  // typical /f/
const LOW_BAND       = [0, 2000];
const FULL_BAND      = [0, 12000];

const ROLLOFF_PCT = 0.85;

// Clinical-strict thresholds
const REQUIRED_MS_CORRECT = 90;       // need longer stable window
const DECAY_MS_AFTER_CORRECT = 120;

const MIN_DB_OVER_NOISE = 14;         // more headroom above noise
const MIN_ZCR = 0.12;
const MAX_FLATNESS_HI = 0.55;         // must be peaky in 7.5–9 kHz
const HI_CORE_SHARE_MIN = 0.55;       // higher dominance of core band
const HI_TOTAL_RATIO_MIN = 4.2;       // (hi_core+hi_aux) / mid_sh
const HI_SUPER_SUPPORT_MIN = 0.25;    // fraction of hi_super vs hi_core (avoid /ʃ/ plateau)

const CENTROID_MIN_HZ = 7200;         // push centroid up
const ROLLOFF85_MIN_HZ = 8000;

const SH_MID_SHARE_MIN = 0.50;        // /ʃ/ classifier
const F_LOW_SHARE_MIN  = 0.45;        // /f/ classifier

// Dominant-peak requirements (helps reject /f/ broadband & noisy /ʃ/)
const PEAK_DOMINANCE_DB = 6.0;        // peak bin must exceed neighborhood by ≥ 6 dB
const PEAK_IN_CORE_REQUIRED = true;

// Spectral slope between mid and high: positive & steep
const MIN_TILT_DB = 8.0;              // mean(7.5–9k) - mean(3–4.5k) in dB

// Optional notch penalty around /ʃ/ band
const SH_NOTCH_PENALTY_DB = 3.0;      // subtract from score if /ʃ/ band too high

// ===== Helpers =====
function dbToLin(db){ return Math.pow(10, db/10); }
function linToDb(l){ return 10*Math.log10(Math.max(l, 1e-12)); }
function clamp(v, lo, hi){ return Math.max(lo, Math.min(hi, v)); }

export class AudioSDetector {
  constructor({ graceMs = DECAY_MS_AFTER_CORRECT, onState } = {}){
    this.ctx=null; this.src=null; this.hp=null; this.an=null;
    this.freqDb=null; this.time=null; this.enabled=false;
    this.sampleRate=44100; this._freqIdx=null; this._bandIdx=null;
    this.onState = onState || (()=>{});
    this.state='silence'; this.graceMs=graceMs;
    this.noiseFloorDb=-60; this.lastCorrectTs=-1e9; this.consecCorrectMs=0;
  }

  async start(){
    if(this.enabled) return;
    this.ctx = new (window.AudioContext||window.webkitAudioContext)({latencyHint:'interactive'});
    this.sampleRate = this.ctx.sampleRate;

    const stream = await navigator.mediaDevices.getUserMedia({
      audio:{
        channelCount:1,
        sampleRate:{ideal:48000},
        noiseSuppression:false,
        echoCancellation:false,
        autoGainControl:false
      }
    });
    this.src = this.ctx.createMediaStreamSource(stream);

    this.hp = this.ctx.createBiquadFilter();
    this.hp.type='highpass'; this.hp.frequency.value=HP_FREQ_HZ; this.hp.Q.value=0.707;

    this.an = this.ctx.createAnalyser();
    this.an.fftSize=FFT_SIZE; this.an.smoothingTimeConstant=SMOOTHING;

    this.freqDb = new Float32Array(this.an.frequencyBinCount);
    this.time   = new Float32Array(this.an.fftSize);

    this.src.connect(this.hp); this.hp.connect(this.an);

    this._freqIdx = this._makeFreqIndexer();

    const b = (a,b)=>this._bandToIdx(a,b);
    this._bandIdx = {
      hi_core:  b(HI_CORE_BAND[0], HI_CORE_BAND[1]),
      hi_super: b(HI_SUPER_BAND[0],HI_SUPER_BAND[1]),
      hi_aux:   b(HI_AUX_BAND[0],  HI_AUX_BAND[1]),
      mid_sh:   b(MID_SH_BAND[0],  MID_SH_BAND[1]),
      low_f:    b(LOW_F_BAND[0],   LOW_F_BAND[1]),
      low:      b(LOW_BAND[0],     LOW_BAND[1]),
      full:     b(FULL_BAND[0],    FULL_BAND[1])
    };

    this.enabled=true; this._setState('silence');
    await this._measureNoiseFloor();
  }

  stop(){
    if(!this.enabled) return;
    try{ this.src.disconnect(); this.hp.disconnect(); this.an.disconnect(); }catch{}
    if(this.ctx?.state!=='closed') this.ctx.close();
    this.enabled=false;
  }

  step(nowMs=performance.now()){
    if(!this.enabled) return {state:'silence', moving:false};

    this.an.getFloatFrequencyData(this.freqDb);
    this.an.getFloatTimeDomainData(this.time);

    const rmsDb = this._rmsDb(this.time);
    const audible = rmsDb > (this.noiseFloorDb + MIN_DB_OVER_NOISE);
    if(!audible){
      this.consecCorrectMs = 0;
      if(this.state!=='silence') this._setState('silence');
      return {state:'silence', moving:false};
    }

    // Band energies (linear)
    const e_hi_core  = this._bandMeanLin(this.freqDb, this._bandIdx.hi_core);
    const e_hi_super = this._bandMeanLin(this.freqDb, this._bandIdx.hi_super);
    const e_hi_aux   = this._bandMeanLin(this.freqDb, this._bandIdx.hi_aux);
    const e_mid_sh   = this._bandMeanLin(this.freqDb, this._bandIdx.mid_sh);
    const e_low_f    = this._bandMeanLin(this.freqDb, this._bandIdx.low_f);
    const e_low      = this._bandMeanLin(this.freqDb, this._bandIdx.low);

    const totalE = e_hi_core + e_hi_super + e_hi_aux + e_mid_sh + e_low_f + e_low + 1e-12;

    const share_hi_core = e_hi_core / totalE;
    const share_mid_sh  = e_mid_sh  / totalE;
    const share_low_f   = e_low_f   / totalE;

    const hi_total_ratio = (e_hi_core + e_hi_aux) / (e_mid_sh + 1e-12);
    const hi_super_support = e_hi_super / (e_hi_core + 1e-12);

    // Features
    const zcr = this._zcr(this.time, this.sampleRate);
    const centroid = this._spectralCentroid(this.freqDb, this.sampleRate);
    const rolloff85 = this._spectralRolloff(this.freqDb, this.sampleRate, ROLLOFF_PCT);
    const flatnessHi = this._spectralFlatness(this.freqDb, this._bandIdx.hi_core);
    const tiltDb = this._bandMeanDb(this.freqDb, this._bandIdx.hi_core) - this._bandMeanDb(this.freqDb, this._bandIdx.mid_sh);
    const kurtHi = this._kurtosis(this.freqDb, this._bandIdx.hi_core);

    // Peak dominance in core band
    const peakInfo = this._peakDominance(this.freqDb, this._bandIdx.hi_core);
    const peakDominant = peakInfo.domDb >= PEAK_DOMINANCE_DB;

    // Notch penalty for strong /ʃ/ band
    const shPenalty = (share_mid_sh > 0.35) ? SH_NOTCH_PENALTY_DB : 0;
    const adjCentroid = centroid - shPenalty*100; // small nudge down if /ʃ/ very strong

    // Classifiers
    const isSh = (
      share_mid_sh >= SH_MID_SHARE_MIN &&
      hi_total_ratio < 2.0 &&
      rolloff85 < 6500
    );

    const isF = (
      share_low_f >= F_LOW_SHARE_MIN &&
      (share_hi_core < 0.40 || hi_total_ratio < 2.2) &&
      rolloff85 < 6500
    );

    const isCorrect = (
      zcr >= MIN_ZCR &&
      flatnessHi <= MAX_FLATNESS_HI &&
      share_hi_core >= HI_CORE_SHARE_MIN &&
      hi_total_ratio >= HI_TOTAL_RATIO_MIN &&
      hi_super_support >= HI_SUPER_SUPPORT_MIN &&
      (PEAK_IN_CORE_REQUIRED ? peakDominant : true) &&
      tiltDb >= MIN_TILT_DB &&
      adjCentroid >= CENTROID_MIN_HZ &&
      rolloff85 >= ROLLOFF85_MIN_HZ &&
      kurtHi >= 3.0 // peaky distribution
    );

    let cls = 'noise';
    if (isSh) cls = 'sh';
    else if (isF) cls = 'f';
    else if (isCorrect) cls = 'correct';
    else cls = 'noise';

    // temporal gate
    const frameMs = 1000 * (this.an.fftSize / this.sampleRate) * (1 - this.an.smoothingTimeConstant);
    if (cls === 'correct'){ this.consecCorrectMs += frameMs; } else { this.consecCorrectMs = 0; }

    const stableCorrect = this.consecCorrectMs >= REQUIRED_MS_CORRECT;
    const moving = stableCorrect;

    const displayState = moving ? 'correct' : cls;
    if (displayState !== this.state) this._setState(displayState);

    return { state: displayState, moving };
  }

  // ===== internals =====
  _setState(s){ this.state=s; try{ this.onState?.(s); }catch{} }

  async _measureNoiseFloor(){
    const samples=[]; const t0=performance.now();
    while(performance.now()-t0<900){
      this.an.getFloatTimeDomainData(this.time);
      samples.push(this._rmsDb(this.time));
      await new Promise(r=>requestAnimationFrame(r));
    }
    samples.sort((a,b)=>a-b);
    const n=Math.max(1, Math.floor(samples.length*0.1));
    const mean = samples.slice(0,n).reduce((s,v)=>s+v,0)/n;
    this.noiseFloorDb = mean;
  }

  _makeFreqIndexer(){
    const N=this.an.frequencyBinCount;
    const binHz = this.sampleRate / (2*N);
    return (hz)=> clamp(Math.floor(hz/binHz), 0, N-1);
  }

  _bandToIdx(hz0,hz1){
    if(!this._freqIdx) this._freqIdx=this._makeFreqIndexer();
    const i0=this._freqIdx(hz0), i1=this._freqIdx(hz1);
    return [Math.min(i0,i1), Math.max(i0,i1)];
  }

  _bandMeanLin(dbArr,[i0,i1]){
    let s=0, n=0;
    for(let i=i0;i<=i1;i++){ s += Math.max(1e-12, dbToLin(dbArr[i])); n++; }
    return s/Math.max(1,n);
  }
  _bandMeanDb(dbArr,[i0,i1]){
    let s=0, n=0;
    for(let i=i0;i<=i1;i++){ s += dbArr[i]; n++; }
    return s/Math.max(1,n);
  }

  _spectralCentroid(dbArr, fs){
    let num=0, den=0; const N=dbArr.length; const binHz=fs/(2*N);
    for(let i=0;i<N;i++){ const a=Math.max(1e-12, dbToLin(dbArr[i])); num+=a*(i*binHz); den+=a; }
    return den>0 ? num/den : 0;
  }

  _spectralRolloff(dbArr, fs, pct){
    const N=dbArr.length, binHz=fs/(2*N);
    let total=0; const lin=new Float32Array(N);
    for(let i=0;i<N;i++){ const a=dbToLin(dbArr[i]); lin[i]=a; total+=a; }
    const target=total*pct; let acc=0, idx=N-1;
    for(let i=0;i<N;i++){ acc+=lin[i]; if(acc>=target){ idx=i; break; } }
    return idx*binHz;
  }

  _spectralFlatness(dbArr,[i0,i1]){
    let geo=0, ar=0, n=0;
    for(let i=i0;i<=i1;i++){ const lin=Math.max(1e-12, dbToLin(dbArr[i])); geo+=Math.log(lin); ar+=lin; n++;
    }
    const G=Math.exp(geo/Math.max(1,n)), A=ar/Math.max(1,n);
    return G/Math.max(1e-12,A);
  }

  _kurtosis(dbArr,[i0,i1]){
    // kurtosis on linear magnitudes within band
    let n=0, vals=[];
    for(let i=i0;i<=i1;i++){ vals.push(Math.max(1e-12, dbToLin(dbArr[i]))); n++; }
    const mean = vals.reduce((s,v)=>s+v,0)/Math.max(1,n);
    const m2 = vals.reduce((s,v)=>s+(v-mean)**2,0)/Math.max(1,n);
    const m4 = vals.reduce((s,v)=>s+(v-mean)**4,0)/Math.max(1,n);
    return m2>0 ? (m4/(m2*m2)) : 0;
  }

  _peakDominance(dbArr,[i0,i1]){
    // Compare max bin to mean of its ±3 neighbors
    let maxDb=-1e9, maxI=i0;
    for(let i=i0;i<=i1;i++){ if(dbArr[i]>maxDb){ maxDb=dbArr[i]; maxI=i; } }
    let neigh=0, cnt=0;
    for(let j=-3;j<=3;j++){
      const k=maxI+j; if(k<0||k>=dbArr.length||k===maxI) continue;
      neigh += dbArr[k]; cnt++;
    }
    const meanNeigh = cnt? (neigh/cnt) : maxDb-0.1;
    return { idx:maxI, domDb: maxDb - meanNeigh, maxDb };
  }

  _rmsDb(timeArr){
    let s=0; for(let i=0;i<timeArr.length;i++){ const v=timeArr[i]; s += v*v; }
    const rms = Math.sqrt(s/Math.max(1,timeArr.length));
    return 20*Math.log10(Math.max(1e-6, rms));
  }

  _zcr(timeArr, fs){
    let crosses=0;
    for(let i=1;i<timeArr.length;i++){
      const a=timeArr[i-1], b=timeArr[i];
      if((a>=0&&b<0)||(a<0&&b>=0)) crosses++;
    }
    const durSec = timeArr.length/fs;
    return crosses/Math.max(1, (timeArr.length-1))/Math.max(1e-6,durSec);
  }
}
