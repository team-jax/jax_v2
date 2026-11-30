// Control page: can0 and the stack, Init, the 14 motors, "this pose is 0 deg" (2026-11-29, simplified: everything the
// footer shows already is gone). The server checks every command again (jax_web.commands).
import { View3D } from './view3d.js';

const $ = (id) => document.getElementById(id);
const esc = (t) => String(t ?? '').replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
const deg = (rad) => (rad * 180) / Math.PI;
const STEPS = [-5, -1, 1, 5];
const BIG_DEG = 10;                        // a typed move larger than this asks first
const SERVO_NAMES = ['가운데 첫', '옆 첫', '엄지 첫', '가운데 끝', '옆 끝', '엄지 끝', '엄지 회전', '손 비틀기', '아래팔 비틀기', '손목 위아래'];
const AK_NAMES = ['', '어깨 앞뒤', '어깨 옆', '위팔', '팔꿈치'];
const title = (r) => (r.kind === 'ak45' ? `AK45 ${r.id}` : `${r.id}`);
const nameOf = (r) => (r.kind === 'ak45' ? AK_NAMES[r.id] : SERVO_NAMES[r.id]) || r.name;

let rows = [], send = null, getState = null, view = null, sel = null, typed = null;   // the selected row; its typed value
const touched = { table: false, camera: false };

// Until the user sets them: on the real robot the arm only (a plain Init moves all ten servos at once), and no table
// check while no camera image comes in (it would only fail).
const on = (id) => !!($(id) && $(id).checked);
export const initCmd = () => ({ cmd: 'init', skip_table: on('skip-table'), skip_servos: on('skip-servos'), table_cm: parseFloat($('table-cm').value) });

export const confirmInit = () => confirm('팔을 늘어뜨린 자세인가요?\n' + (on('skip-servos') ? '팔에만 힘이 들어갑니다 (서보는 움직이지 않음).'
  : '손의 서보 10개가 한꺼번에 움직입니다. 손을 치우세요.') + (on('skip-table') ? '\n(책상 높이 확인 건너뜀)' : ''));

export function showCtl() {                 // the 3D view is made the first time the page is shown
  if (!view) view = new View3D($('view3d-ctl'), { ghost: true });
  const s = getState && getState();
  if (s) view.update(s);
}

function current(s) {
  const cur = {};
  if (s && s.joints) for (const [k, v] of Object.entries(s.joints)) cur[k] = deg(v);
  for (const r of rows) if (r.kind !== 'ak45') delete cur[r.joint];
  return Object.assign(cur, (s && s.servo_deg) || {});
}

export async function initCtl(sendFn, stateFn) {
  send = sendFn; getState = stateFn;
  const camera = () => on('stack-camera');
  $('can-up').addEventListener('click', () => send({ cmd: 'can_up' }));
  $('stack-camera').addEventListener('change', () => { touched.camera = true; });
  // the same choice on both pages; off: Init powers the fingers and the wrist too (a grasp needs them)
  for (const [a, b] of [['skip-servos', 'skip-servos-main'], ['skip-servos-main', 'skip-servos']]) $(a).addEventListener('change', () => { $(b).checked = $(a).checked; });
  $('skip-table').addEventListener('change', () => { touched.table = true; });
  const warn = '스택을 끄면 팔이 떨어집니다. 팔을 받쳤나요?';
  $('stack-start').addEventListener('click', () => send({ cmd: 'stack_start', camera: camera() }));
  $('stack-stop').addEventListener('click', () => { if (confirm(warn)) send({ cmd: 'stack_stop' }); });
  $('stack-restart').addEventListener('click', () => { if (confirm(warn)) send({ cmd: 'stack_restart', camera: camera() }); });
  $('init2').addEventListener('click', () => {
    if (confirmInit()) send(initCmd());
  });
  $('zero-here').addEventListener('click', () => {
    if (confirm('지금 자세를 모든 서보의 0°로 저장합니다. 움직이지 않습니다.')) send({ cmd: 'zero_here' });
  });
  const box = $('joints');
  box.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (b) move(rowOf(b), null, +b.dataset.step);
  });
  // which motor: the row under the pointer, or (with the camera brought there) the one pressed / typed in
  box.addEventListener('pointerover', (e) => { if (view && e.target.closest('.mrow')) view.select(rowOf(e.target).joint); });
  box.addEventListener('pointerleave', () => { if (view) view.select(sel && sel.joint); });
  const pick = (e) => { if (e.target.closest('.mrow')) choose(rowOf(e.target)); };
  box.addEventListener('pointerdown', pick);
  box.addEventListener('focusin', pick);
  // a typed value is shown in blue and goes out on Enter only (leaving the field or Esc drops it)
  box.addEventListener('input', (e) => { typed = parseFloat(e.target.value); ghost(); });
  box.addEventListener('keydown', (e) => {
    if (!e.target.matches('input')) return;
    if (e.key === 'Enter') { const r = rowOf(e.target), v = typed; e.target.blur(); if (v !== null) move(r, v); }
    if (e.key === 'Escape') e.target.blur();
  });
  box.addEventListener('focusout', () => { typed = null; ghost(); });
  try { rows = (await (await fetch('/joints.json')).json()).joints || []; } catch (e) { rows = []; }
  build();
}

const rowOf = (el) => rows.find((r) => r.joint === el.closest('.mrow').dataset.joint);

function choose(r) {
  if (sel !== r) { sel = r; typed = null; }
  document.querySelectorAll('.mrow').forEach((el) => el.classList.toggle('sel', el.dataset.joint === r.joint));
  $('view-name').textContent = `${title(r)} ${nameOf(r)}`;
  if (view) view.select(r.joint, true);
}

// the pose now with the selected joint at the typed value, translucent
function ghost() {
  if (!view) return;
  if (!sel || typed === null || !Number.isFinite(typed)) { view.setGhost(null); return; }
  const j = Object.fromEntries(Object.entries(current(getState())).map(([k, v]) => [k, (v * Math.PI) / 180]));
  j[sel.joint] = (Math.min(Math.max(typed, sel.lo), sel.hi) * Math.PI) / 180;
  view.setGhost(j, sel.joint);
}

// one joint: to `to` deg, or by `step` from where it is; step 0 = give a servo power (it goes to 0 deg)
function move(r, to, step = 0) {
  const cur = current(getState())[r.joint], known = cur !== undefined;
  let d = to === null ? Math.round(((known ? cur : 0) + step) * 10) / 10 : to;
  if (!Number.isFinite(d)) return;
  if (d < r.lo || d > r.hi) { alert(`${nameOf(r)}: ${r.lo}…${r.hi}° 안에서만 됩니다`); return; }
  if (!known && !confirm(`${title(r)} ${nameOf(r)}에 힘을 넣습니다. 바로 ${d}°로 갑니다. 손을 치웠나요?`)) return;
  if (known && Math.abs(d - cur) > BIG_DEG && !confirm(`${title(r)} ${nameOf(r)}: ${cur.toFixed(1)}° → ${d}° 한 번에 움직입니다.`)) return;
  send({ cmd: 'joint', joint: r.joint, deg: d });
}

function build() {
  $('joints').innerHTML = ['ak45', 'finger', 'servo'].map((dev) => `<div class="mgrp">${rows.filter((r) => r.dev === dev).map((r) =>
    `<div class="mrow" data-joint="${esc(r.joint)}"><b>${esc(title(r))}</b><span class="nm">${esc(nameOf(r))}</span>
      <span class="off"><button data-step="0">힘 넣기</button></span>
      <span class="st">${STEPS.slice(0, 2).map((d) => `<button data-step="${d}">−${-d}</button>`).join('')}<input type="number" step="0.5" min="${r.lo}" max="${r.hi}">${STEPS.slice(2).map((d) => `<button data-step="${d}">+${d}</button>`).join('')}</span></div>`).join('')}</div>`).join('');
}

function dot(el, cls) { el.querySelector('i').className = cls; }

export function renderCtl(s, busy) {
  const real = s.mode === 'REAL', h = s.host || {}, c0 = h.can0, sk = h.stack;
  if (!touched.table) $('skip-table').checked = real && !s.camera;
  // --- can0 and the stack (real robot only); a button only while there is something to press
  $('conn').hidden = !real;
  const shortQ = !!c0 && c0.up && (c0.qlen ?? 0) < 1000, canOk = !!c0 && c0.up && !shortQ && !c0.listen_only;
  dot($('c-can'), !c0 ? '' : canOk ? (c0.state === 'ERROR-ACTIVE' ? 'ok' : 'warn') : 'bad');
  $('c-can-d').textContent = !c0 ? '' : !c0.exists ? '어댑터 없음' : !c0.up ? '꺼짐' : c0.listen_only ? '듣기 전용' : shortQ ? '큐 짧음' : c0.state === 'ERROR-ACTIVE' ? '' : c0.state;
  $('can-up').hidden = !c0 || !c0.exists || canOk;
  $('can-up').disabled = busy.has('can_up');
  const state = sk ? sk.state : 'none', up = state === 'running' || state === 'external', missing = (sk && sk.missing) || [];
  const stackBusy = s.grasp.running || ['stack_start', 'stack_stop', 'stack_restart'].some((c) => busy.has(c));
  for (const [id, show] of [['stack-row', !!sk], ['cam-opt', state === 'stopped'], ['stack-start', state === 'stopped'], ['stack-restart', up], ['stack-stop', up]]) $(id).hidden = !show;
  dot($('c-stack'), missing.length ? 'bad' : up ? 'ok' : '');
  $('c-stack-d').textContent = missing.length ? `${missing.join(', ')} 없음` : '';
  for (const id of ['stack-start', 'stack-restart', 'stack-stop']) $(id).disabled = stackBusy;
  if (sk && !touched.camera && sk.camera_default !== undefined) $('stack-camera').checked = sk.camera_default;
  // --- Init
  const armed = !s.stale.can && s.can.armed && !s.can.estop, mark = $('init2-mark');
  mark.textContent = busy.has('init') ? '…' : s.can.estop && !s.stale.can ? 'STOP' : armed ? '✓' : '';
  mark.className = !busy.has('init') && armed ? 'ok' : 'warn';
  $('init2').disabled = s.grasp.running || busy.has('init');
  // --- motors
  const cur = current(s), off = !armed || s.grasp.running;
  for (const r of rows) {
    const el = document.querySelector(`.mrow[data-joint="${r.joint}"]`), v = cur[r.joint], known = armed && v !== undefined;
    if (!el) continue;
    el.classList.toggle('on', known || r.kind === 'ak45');
    const input = el.querySelector('input');
    if (document.activeElement !== input) input.value = v === undefined ? '' : (Math.round(v * 10) / 10 + 0).toFixed(1).replace(/^-0\.0$/, '0.0');
    input.disabled = off || (r.kind !== 'ak45' && !known);
    el.querySelectorAll('button').forEach((b) => {
      const d = (v ?? 0) + +b.dataset.step;
      b.disabled = off || (+b.dataset.step !== 0 && (!known || d < r.lo - 1e-6 || d > r.hi + 1e-6));
    });
  }
  const c = s.servo_cal;
  $('zero-here').hidden = !real;
  $('zero-here').disabled = off || !c || !c.file || busy.has('zero_here');
  // --- the one thing worth reading: a preset problem, else the last refused command
  const bad = (s.results || []).filter((x) => !x.accepted).pop();
  $('last').textContent = real && c && c.error ? c.error : bad && bad.t_ago < 20 ? bad.reason : '';
  if (view && document.body.classList.contains('ctlv')) view.update(s);
}
