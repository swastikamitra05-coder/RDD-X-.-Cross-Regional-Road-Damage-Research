/**
 * Keeps only the newest request alive. begin() cancels the previous one; check
 * `signal.aborted` after every await so a late reply is never shown for a
 * different image.
 *
 * begin(true) marks that a newly chosen image is still loading, until chosen().
 */
export function createLatest() {
  let current = null
  let choosing = false
  return {
    begin(isChoice = false) {
      current?.abort()
      current = new AbortController()
      choosing = isChoice
      return current.signal
    },
    chosen(signal) {
      if (current?.signal === signal) choosing = false
    },
    isChoosing: () => choosing,
    cancel: () => {
      current?.abort()
      choosing = false
    },
  }
}
