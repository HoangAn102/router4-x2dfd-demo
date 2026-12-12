import React, { useEffect, useState } from 'react';
import { ShieldCheck, AlertOctagon, AlertTriangle, Brain, Cpu, Compass, Clock, CheckCircle2, Loader2 } from 'lucide-react';
import { threeLabelView } from '../threeLabel.js';
import { pollExplanation } from '../explanationPoll';

// V5 option C: when the backend runs with EXPLANATION_ASYNC=true the verdict arrives first
// (provenance.explanation_status === 'pending') and the explanation is fetched afterwards.
function useAsyncExplanation(result) {
  const pending = result?.provenance?.explanation_status === 'pending';
  const requestId = result?.request_id;
  const [fetched, setFetched] = useState(null);  // {requestId, status, explanation, ...}
  const [partial, setPartial] = useState(null);  // {requestId, text} while the backend streams (V6)
  useEffect(() => {
    if (!pending || !requestId) return undefined;
    let cancelled = false;
    pollExplanation(requestId, {
      isCancelled: () => cancelled,
      onPartial: (text) => { if (!cancelled) setPartial({ requestId, text }); },
    }).then((r) => {
      if (!cancelled) setFetched({ ...r, requestId });
    });
    return () => { cancelled = true; };
  }, [pending, requestId]);
  if (!pending) return null;
  if (fetched?.requestId === requestId) return fetched;
  if (partial?.requestId === requestId) return { status: 'streaming', partial: partial.text };
  return { status: 'pending' };
}

export default function ImageResultCard({ result }) {
  const asyncExplanation = useAsyncExplanation(result);
  if (!result || !result.final) return null;

  // V7 B2: three-label display when the backend sends verdict_3 (score and binary verdict unchanged).
  const v3 = threeLabelView(result.final);
  const isFake = v3 ? v3.kind !== 'real' : result.final.verdict === 'FAKE';
  const fakeProb = (result.final.fake_probability * 100).toFixed(1);
  const realProb = (result.final.real_probability * 100).toFixed(1);
  const displayProb = isFake ? fakeProb : realProb;
  const displayProbLabel = isFake
    ? 'Xác suất Giả mạo (P_fake)'
    : 'Xác suất Ảnh thật (P_real)';
  const routerConf = ((result.router?.router_confidence || 0) * 100).toFixed(1);
  const margin = ((result.router?.margin || 0) * 100).toFixed(1);
  const rawExpert = ((result.expert?.raw_score || 0) * 100).toFixed(1);
  const calExpert = ((result.expert?.calibrated_score || 0) * 100).toFixed(1);

  // Strict explanation rule: Render only if explanation exists and is non-empty string
  const explanationStreaming = asyncExplanation?.status === 'streaming';
  const explanationPending = asyncExplanation?.status === 'pending';
  const explanation = asyncExplanation ? asyncExplanation.explanation : result.final.explanation;
  const explanationConsistent = asyncExplanation ? asyncExplanation.explanation_consistent : result.final.explanation_consistent;
  const hasExplanation = typeof explanation === 'string' && explanation.trim().length > 0;
  const explanationMissing = asyncExplanation && !explanationPending && !explanationStreaming && !hasExplanation;
  const threshold = ((result.final.decision_threshold ?? 0.5) * 100).toFixed(1);

  // Presentation-only trust flag from the backend (verdict is unchanged)
  const reliability = result.reliability;
  const isLowReliability = reliability?.level === 'low';
  const reliabilityReasons = Array.isArray(reliability?.reasons) ? reliability.reasons : [];

  return (
    <div className="result-container">
      {/* 1. Verdict Banner */}
      <div className={`verdict-banner ${v3 ? v3.kind : (isFake ? 'fake' : 'real')}`}>
        <div className="verdict-badge-box">
          <div className="verdict-icon">
            {v3?.kind === 'uncertain'
              ? <AlertTriangle size={36} />
              : (isFake ? <AlertOctagon size={36} /> : <ShieldCheck size={36} />)}
          </div>
          <div>
            <div className="verdict-text-label">Phán Quyết Pháp Y AI</div>
            <div className="verdict-title">{v3 ? v3.title : result.final.verdict}</div>
            {v3?.note && <div className={`verdict-note ${v3.kind}`}>{v3.note}</div>}
          </div>
        </div>

        <div className="score-metric-box">
          <div className={`score-metric-val ${v3?.kind === 'uncertain' ? 'text-uncertain' : (isFake ? 'text-fake' : 'text-real')}`}>
            {displayProb}%
          </div>
          <div className="score-metric-desc">{displayProbLabel}</div>
        </div>
      </div>

      {/* 1b. Low-reliability warning */}
      {isLowReliability && (
        <div className="reliability-warning" role="alert">
          <AlertTriangle size={20} className="reliability-warning-icon" aria-hidden="true" />
          <div>
            <div className="reliability-warning-title">
              Độ tin cậy thấp: ảnh có thể nằm ngoài dữ liệu mô hình đã học. Kết quả chỉ mang tính tham khảo.
            </div>
            {reliabilityReasons.length > 0 && (
              <ul className="reliability-warning-list">
                {reliabilityReasons.map((reason, i) => (
                  <li key={i}>{reason}</li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}

      {/* 2a. Async explanation placeholder (verdict already shown above) */}
      {(explanationPending || explanationMissing) && (
        <div className="explanation-block" aria-live="polite">
          <div className="explanation-header">
            {explanationPending ? <Loader2 size={20} className="spin" /> : <Brain size={20} />}
            <span>Phân Tích Lý Luận Từ Mô Hình Đa Phương Thức (LLaVA Reasoning)</span>
          </div>
          <p className="explanation-note">
            {explanationPending
              ? 'Đang tạo lời giải thích… (kết luận ở trên đã có, thường thêm khoảng 10 giây)'
              : 'Không lấy được lời giải thích cho ảnh này. Kết luận ở trên không bị ảnh hưởng.'}
          </p>
        </div>
      )}

      {/* 2b. V6 streaming: text generated so far (display only; replaced by the final text when ready) */}
      {explanationStreaming && (
        <div className="explanation-block" aria-live="polite" aria-busy="true">
          <div className="explanation-header">
            <Loader2 size={20} className="spin" />
            <span>Phân Tích Lý Luận Từ Mô Hình Đa Phương Thức (LLaVA Reasoning)</span>
          </div>
          <p className="explanation-body streaming-text">{asyncExplanation.partial}<span className="stream-cursor" aria-hidden="true">▍</span></p>
        </div>
      )}

      {/* 2. AI Reasoning & Explanation Block (Strict Gate: Render only if non-null) */}
      {hasExplanation && (
        <div className="explanation-block">
          <div className="explanation-header">
            <Brain size={20} />
            <span>Phân Tích Lý Luận Từ Mô Hình Đa Phương Thức (LLaVA Reasoning)</span>
          </div>
          <p className="explanation-body">{explanation}</p>
          {v3?.kind === 'uncertain' && (
            <p className="explanation-note">
              Điểm nằm trong vùng không chắc chắn; lời giải thích của mô hình có thể nghiêng về một phía. Kết luận vẫn là KHÔNG CHẮC.
            </p>
          )}
          {explanationConsistent === false && v3?.kind !== 'uncertain' && (
            <p className="explanation-note">Lời giải thích không nhất quán với kết luận.</p>
          )}
          {result.provenance?.llava_uses_image === 'false' && (
            <p className="explanation-note">
              Văn bản do mô hình ngôn ngữ sinh dựa trên điểm chuyên gia; mô hình không phân tích trực tiếp ảnh.
            </p>
          )}
        </div>
      )}

      {/* 3. Detailed Multimodal Breakdown */}
      <div className="detail-grid">
        {/* Router4 Decision Card */}
        <div className="metric-card">
          <div className="metric-card-header">
            <span className="metric-card-title">1. Định Tuyến Router4</span>
            <Compass size={18} className="icon-accent" />
          </div>
          <div className="metric-card-val text-accent-soft">
            {result.router?.selected_alias || result.router?.selected_expert}
          </div>
          <div className="metric-card-sub">
            Độ tin cậy: <strong>{routerConf}%</strong> • Biên độ cách biệt: <strong>{margin}%</strong>
          </div>
        </div>

        {/* Selected Expert & Calibrator Card */}
        <div className="metric-card">
          <div className="metric-card-header">
            <span className="metric-card-title">2. Điểm Chuyên Gia & Hiệu Chuẩn</span>
            <Cpu size={18} className="icon-pink" />
          </div>
          <div className="metric-card-val">
            {calExpert}%
          </div>
          <div className="metric-card-sub">
            Điểm thô: <strong>{rawExpert}%</strong> • Hiệu chuẩn giáo viên: <strong>{calExpert}%</strong>
          </div>
        </div>

        {/* Final Continuous Score Card */}
        <div className="metric-card">
          <div className="metric-card-header">
            <span className="metric-card-title">3. Điểm Pháp Y Cuối (X²-DFD)</span>
            <CheckCircle2 size={18} className="icon-real" />
          </div>
          <div className="metric-card-val">
            {fakeProb}% <span style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>/ 100%</span>
          </div>
          <div className="metric-card-sub">
            Xác thực: <strong>{realProb}% Thật</strong> • Ngưỡng: <strong>{v3 ? v3.thresholdText : `${threshold}%`}</strong>
          </div>
        </div>
      </div>

      {/* 4. Processing Timing & Traceability */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '12px 18px', background: 'var(--surface-faint)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)', fontSize: '0.82rem', color: 'var(--text-muted)', flexWrap: 'wrap', gap: '8px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <Clock size={14} />
          <span>Thời gian xử lý: <strong>{result.timing_ms?.total || 0} ms</strong> (Định tuyến: {result.timing_ms?.routing || 0}ms, Chuyên gia: {result.timing_ms?.expert_inference || 0}ms, LLaVA: {result.timing_ms?.x2dfd_inference || 0}ms)</span>
        </div>
        <div style={{ fontFamily: 'var(--font-mono)' }}>
          Request ID: {result.request_id?.slice(0, 8)}...
        </div>
      </div>
    </div>
  );
}
