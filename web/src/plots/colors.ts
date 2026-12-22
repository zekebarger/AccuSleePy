// The viridis colormap from matplotlib, as 256 hexadecimal RGB values
const VIRIDIS =
  '44015444025645045745055946075a46085c460a5d460b5e470d60470e61471063471164471365481467481668481769' +
  '48186a481a6c481b6d481c6e481d6f481f70482071482173482374482475482576482677482878482979472a7a472c7a' +
  '472d7b472e7c472f7d46307e46327e46337f463480453581453781453882443983443a83443b84433d84433e85423f85' +
  '4240864241864142874144874045884046883f47883f48893e49893e4a893e4c8a3d4d8a3d4e8a3c4f8a3c508b3b518b' +
  '3b528b3a538b3a548c39558c39568c38588c38598c375a8c375b8d365c8d365d8d355e8d355f8d34608d34618d33628d' +
  '33638d32648e32658e31668e31678e31688e30698e306a8e2f6b8e2f6c8e2e6d8e2e6e8e2e6f8e2d708e2d718e2c718e' +
  '2c728e2c738e2b748e2b758e2a768e2a778e2a788e29798e297a8e297b8e287c8e287d8e277e8e277f8e27808e26818e' +
  '26828e26828e25838e25848e25858e24868e24878e23888e23898e238a8d228b8d228c8d228d8d218e8d218f8d21908d' +
  '21918c20928c20928c20938c1f948c1f958b1f968b1f978b1f988b1f998a1f9a8a1e9b8a1e9c891e9d891f9e891f9f88' +
  '1fa0881fa1881fa1871fa28720a38620a48621a58521a68522a78522a88423a98324aa8325ab8225ac8226ad8127ad81' +
  '28ae8029af7f2ab07f2cb17e2db27d2eb37c2fb47c31b57b32b67a34b67935b77937b87838b9773aba763bbb753dbc74' +
  '3fbc7340bd7242be7144bf7046c06f48c16e4ac16d4cc26c4ec36b50c46a52c56954c56856c66758c7655ac8645cc863' +
  '5ec96260ca6063cb5f65cb5e67cc5c69cd5b6ccd5a6ece5870cf5773d05675d05477d1537ad1517cd2507fd34e81d34d' +
  '84d44b86d54989d5488bd6468ed64590d74393d74195d84098d83e9bd93c9dd93ba0da39a2da37a5db36a8db34aadc32' +
  'addc30b0dd2fb2dd2db5de2bb8de29bade28bddf26c0df25c2df23c5e021c8e020cae11fcde11dd0e11cd2e21bd5e21a' +
  'd8e219dae319dde318dfe318e2e418e5e419e7e419eae51aece51befe51cf1e51df4e61ef6e620f8e621fbe723fde725'

// matplotlib's tab10 colors, in the order used by the desktop app: 1234567890.
// The gray that is normally used for 8 was replaced, since undefined epochs are gray.
const STATE_COLORS = [
  '#1f77b4',
  '#ff7f0e',
  '#2ca02c',
  '#d62728',
  '#9467bd',
  '#8c564b',
  '#e377c2',
  '#4040ff',
  '#bcbd22',
  '#17becf',
]

type RGB = readonly [number, number, number]

/** Colors in the plots that depend on the theme */
interface Palette {
  background: RGB
  text: string
  muted: string
  frame: string
  trace: string
  /** the current epoch, and the range shown in the lower plots */
  marker: string
  currentEpoch: string
  hover: string
  /** epochs without a label: the only gray one. White text has to be readable on top of this. */
  undefined: string
  lowConfidence: RGB
}

const LIGHT: Palette = {
  background: [255, 255, 255],
  text: '#30343b',
  muted: '#6b7280',
  frame: '#c9cdd4',
  trace: '#22262d',
  marker: '#d6204e',
  currentEpoch: 'rgb(214 32 78 / 2.24%)',
  hover: 'rgb(107 114 128 / 60%)',
  undefined: '#3b3f46',
  lowConfidence: [255, 0, 0],
}

const DARK: Palette = {
  // this matches --plot in style.css
  background: [20, 23, 28],
  text: '#d5d9e0',
  muted: '#98a0ad',
  frame: '#3a404b',
  trace: '#dde1e7',
  marker: '#ff5c85',
  currentEpoch: 'rgb(255 92 133 / 6.4%)',
  hover: 'rgb(200 205 215 / 60%)',
  undefined: '#565c67',
  lowConfidence: [230, 40, 50],
}

export let palette = LIGHT

export function setPalette(isDark: boolean): void {
  palette = isDark ? DARK : LIGHT
}

export function formatRGB([r, g, b]: RGB): string {
  return `rgb(${r} ${g} ${b})`
}

/** Get the background color for a confidence score, between 0 and 1. */
export function getConfidenceColor(score: number): string {
  const { background, lowConfidence } = palette
  const mix = (channel: 0 | 1 | 2) =>
    Math.round(lowConfidence[channel] + (background[channel] - lowConfidence[channel]) * score)
  return formatRGB([mix(0), mix(1), mix(2)])
}

/** Get the color used to represent a brain state. */
export function getStateColor(digit: number): string {
  return STATE_COLORS[(digit + 9) % 10]
}

/** Create a lookup table of colors, in the byte order used by ImageData. */
export function createColormap(): Uint32Array {
  const bytes = new Uint8ClampedArray(256 * 4)
  for (let i = 0; i < 256; i++) {
    for (let channel = 0; channel < 3; channel++) {
      const start = i * 6 + channel * 2
      bytes[i * 4 + channel] = Number.parseInt(VIRIDIS.slice(start, start + 2), 16)
    }
    bytes[i * 4 + 3] = 255
  }
  return new Uint32Array(bytes.buffer)
}
