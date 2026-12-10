"use client";

import { useMemo, useState } from "react";
import { evaluate, expectedPeriods, scaleRetention } from "@/lib/economics";
import { Badge, fmt } from "@/components/ui";

type Props = { r: number[]; tail: number; onlineShare: number; price: number };

function Slider({ label, value, min, max, step, onChange, show }: {
  label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void; show: string;
}) {
  return (
    <label className="block">
      <div className="flex justify-between text-xs">
        <span className="text-muted">{label}</span>
        <span className="font-medium tabular-nums">{show}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(+e.target.value)} className="mt-1 w-full" />
    </label>
  );
}

export default function Simulator({ r, tail, onlineShare, price }: Props) {
  const [ad, setAd] = useState(2500);
  const [com, setCom] = useState(0.25);
  const [P, setP] = useState(price);
  const [r1, setR1] = useState(r[0]);
  const [online, setOnline] = useState(onlineShare);
  const [disc, setDisc] = useState(0);

  const v = useMemo(() => {
    const s = scaleRetention(r, tail, r1);
    const E = expectedPeriods(s.r, s.tail, 60, disc);
    return evaluate(P, ad, com, online, s.r[0] * (1 - disc), E);
  }, [ad, com, P, r1, online, disc, r, tail]);

  const reset = () => { setAd(2500); setCom(0.25); setP(price); setR1(r[0]); setOnline(onlineShare); setDisc(0); };

  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <div className="space-y-4">
        <Slider label="Ad cost per paying student" value={ad} min={1000} max={5000} step={100} onChange={setAd} show={fmt.dzd(ad)} />
        <Slider label="Platform commission" value={com} min={0.1} max={0.4} step={0.01} onChange={setCom} show={fmt.pct(com)} />
        <Slider label="Price per paid period" value={P} min={1000} max={15000} step={500} onChange={setP} show={fmt.dzd(P)} />
        <Slider label="Retention r1 (whole curve scales)" value={r1} min={0.3} max={0.95} step={0.01} onChange={setR1} show={fmt.pct(r1, 0)} />
        <Slider label="Online payment share (2% card fee)" value={online} min={0} max={1} step={0.01} onChange={setOnline} show={fmt.pct(online)} />
        <Slider label="Ad-student retention discount" value={disc} min={0} max={0.4} step={0.05} onChange={setDisc} show={fmt.pct(disc)} />
        <button onClick={reset} className="text-xs text-accent hover:underline">Reset to base case</button>
      </div>
      <div className="rounded-xl border border-line p-5">
        <div className="flex items-center justify-between">
          <span className="text-sm font-semibold">Platform verdict</span>
          <Badge ok={v.viable} />
        </div>
        <dl className="mt-4 grid grid-cols-2 gap-4 text-sm">
          <Item label="E[paid periods]" value={v.expected_periods.toFixed(2)} />
          <Item label="Net take c′" value={fmt.pct(v.net_take, 2)} />
          <Item label="Platform lifetime" value={fmt.dzd(v.platform_ltv)} />
          <Item label="Teacher lifetime" value={fmt.dzd(v.teacher_ltv)} />
          <Item label="Lifetime / ad cost (≥ 3×)" value={fmt.x(v.ltv_multiple)} ok={v.pass_ltv} />
          <Item label="2-period payback (≥ ad cost)" value={fmt.dzd(v.payback_2p)} ok={v.pass_payback} />
          <Item label="Break-even constant r*" value={v.r_star_const > 0 ? fmt.pct(v.r_star_const, 1) : "any"} />
          <Item label="Min price (both rules)" value={fmt.dzd(Math.max(v.p_min_payback, v.p_min_ltv))} />
        </dl>
      </div>
    </div>
  );
}

function Item({ label, value, ok }: { label: string; value: string; ok?: boolean }) {
  return (
    <div>
      <dt className="text-xs text-muted">{label}</dt>
      <dd className={`mt-0.5 text-lg font-semibold tabular-nums ${ok === undefined ? "" : ok ? "text-good" : "text-bad"}`}>{value}</dd>
    </div>
  );
}
