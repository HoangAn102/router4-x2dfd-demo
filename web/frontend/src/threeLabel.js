/** V7 B2: display model for the backend three-label verdict (verdict_3). Null when absent. */
export function threeLabelView(final) {
  const v = final?.verdict_3;
  const t = final?.three_label_thresholds;
  if (!['REAL', 'FAKE', 'UNCERTAIN'].includes(v)) return null;
  const pct = (x) => (typeof x === 'number' ? `${(x * 100).toFixed(1)}%` : '?');
  const thresholdText = `Thật < ${pct(t?.t_low)} ≤ Không chắc < ${pct(t?.t_high)} ≤ Giả`;
  if (v === 'FAKE') return { kind: 'fake', title: 'GIẢ', note: null, thresholdText };
  if (v === 'REAL') return { kind: 'real', title: 'THẬT', note: 'Không có hệ thống nào đúng 100%', thresholdText };
  return { kind: 'uncertain', title: 'KHÔNG CHẮC', note: 'Hãy gọi điện xác minh trực tiếp với người thân', thresholdText };
}
