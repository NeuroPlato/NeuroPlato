// Rasterize the same three-source interpolation, lighting and HCP outlines as the Lab.
async function createRenderer(atlas) {
  const {w, h, cw, ch} = atlas;
  function unpack(encoded, Type) {
    return new Type(Uint8Array.from(atob(encoded), c => c.charCodeAt(0)).buffer);
  }
  async function image(src) {
    const img = new Image();
    img.src = src;
    await img.decode();
    return img;
  }
  const [shade, lines] = await Promise.all([image(atlas.shade), image(atlas.lines)]);
  const pixels = unpack(atlas.pix, Uint32Array);
  const ids = unpack(atlas.idx, Uint16Array);
  const weights = unpack(atlas.wt, Uint8Array);
  const hot = Array.from({length:256}, (_, i) => {
    const x = i / 255;
    return [x/.365, (x-.365)/.381, (x-.746)/.254].map(t => Math.round(255*Math.min(1,Math.max(0,t))));
  });
  const canvas = document.createElement('canvas');
  canvas.width = cw;
  canvas.height = ch;
  const plane = canvas.getContext('2d');
  const field = plane.createImageData(cw, ch);
  const signed = Array.from({length:511}, (_, i) => (i < 255 ? [19,77,184] : [201,19,33])
    .map(v => 255 + Math.round((v-255)*Math.abs(i-255)/255)));
  return function draw(target, values, scale, difference=false) {
    if(target.width!==w){target.width=w;target.height=h}
    for (let q = 0, j = 0; q < pixels.length; q++, j += 3) {
      const value = values[ids[j]] * weights[j] + values[ids[j+1]] * weights[j+1]
                  + values[ids[j+2]] * weights[j+2];
      const rgb = difference ? signed[Math.max(0, Math.min(510, 255+Math.round(value*scale)))] : hot[Math.min(255, Math.max(0, Math.round(value * scale)))];
      const at = 4 * pixels[q];
      field.data[at] = rgb[0];
      field.data[at+1] = rgb[1];
      field.data[at+2] = rgb[2];
      field.data[at+3] = 255;
    }
    plane.putImageData(field, 0, 0);
    const ctx = target.getContext('2d');
    ctx.clearRect(0, 0, w, h);
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(canvas, 0, 0, w, h);
    ctx.globalCompositeOperation = 'destination-in';
    ctx.drawImage(shade, 0, 0);
    ctx.globalCompositeOperation = 'multiply';
    ctx.drawImage(shade, 0, 0);
    ctx.globalCompositeOperation = 'source-over';
    ctx.drawImage(lines, 0, 0);
    // The original outline omits three labels of small, visible parcels.
    ctx.font = 'bold 19px Arial';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineWidth = 5;
    ctx.lineJoin = 'round';
    ctx.strokeStyle = 'rgba(30,32,48,.85)';
    ctx.fillStyle = 'white';
    for (const [name,x,y] of atlas.labels) {
      ctx.strokeText(name,x,y);
      ctx.fillText(name,x,y);
    }
  };
}
