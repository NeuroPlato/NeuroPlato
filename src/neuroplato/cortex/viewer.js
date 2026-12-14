const renderer = createRenderer(atlas);
let selected = 7;
async function mount() {
  const root = element.querySelector('.np-source');
  if (!root || root.dataset.ready) return;
  root.dataset.ready = 'loading';
  const draw = await renderer;
  const range = root.querySelector('input');
  const button = root.querySelector('.np-play');
  const gain = root.querySelector('select');
  const step = Number(root.dataset.ms);
  const scores = root.dataset.r.split(',');
  const series = Array.from(root.querySelectorAll('canvas'), canvas => ({
    canvas,
    values: Int8Array.from(atob(canvas.dataset.map), c => c.charCodeAt(0)),
    scale: Number(canvas.dataset.step) / Number(root.dataset.limit)
  }));
  function paint() {
    selected = range.valueAsNumber;
    const time = Math.round(selected*step) + '–' + Math.round((selected+1)*step) + ' ms';
    root.querySelector('output').textContent = time;
    range.setAttribute('aria-valuetext', time);
    const start = selected * atlas.nv;
    root.querySelector('.np-max').textContent = '+' + (root.dataset.limit / gain.value).toFixed(3) + ' dSPM';
    for (const s of series) draw(s.canvas, s.values.subarray(start, start+atlas.nv), s.scale * gain.value);
    if (scores[selected]) root.querySelector('.np-score').textContent = 'Mean sensor r = ' + scores[selected];
  }
  let timer;
  function pause() {
    clearInterval(timer);
    timer = null;
    button.textContent = 'Play';
    button.setAttribute('aria-label','Play time course');
  }
  button.onclick = () => {
    if (timer) return pause();
    button.textContent = 'Pause';
    button.setAttribute('aria-label','Pause time course');
    timer = setInterval(() => {
      if (!root.isConnected || !root.offsetWidth || document.hidden) return pause();
      range.value = (range.valueAsNumber + 1) % (Number(range.max) + 1);
      paint();
    }, 160);
  };
  range.oninput = () => { pause(); paint(); };
  gain.onchange = paint;
  range.value = selected;
  paint();
  root.dataset.ready = 'true';
}
mount();
if (typeof watch === 'function') watch('value', mount);
else new MutationObserver(mount).observe(element, {childList:true, subtree:true});
