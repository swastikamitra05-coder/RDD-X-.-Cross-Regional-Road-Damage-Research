/** Reads an on/off setting. Capital letters and surrounding spaces do not matter. */
export const isTrue = (value) => String(value ?? '').trim().toLowerCase() === 'true'
