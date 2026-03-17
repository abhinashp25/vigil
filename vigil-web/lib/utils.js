export function uid() { return Math.random().toString(36).slice(2, 9) }

export function formatTime(date) {
  return new Intl.DateTimeFormat('en', { hour: '2-digit', minute: '2-digit' }).format(
    date instanceof Date ? date : new Date(date)
  )
}

export function truncate(str, n = 50) {
  return str.length > n ? str.slice(0, n) + '…' : str
}

export function parseContent(text) {
  const parts = []
  const re    = /```(\w*)\n?([\s\S]*?)```/g
  let last = 0, match
  while ((match = re.exec(text)) !== null) {
    if (match.index > last) parts.push({ type: 'text', value: text.slice(last, match.index) })
    parts.push({ type: 'code', lang: match[1] || 'text', value: match[2].trim() })
    last = match.index + match[0].length
  }
  if (last < text.length) parts.push({ type: 'text', value: text.slice(last) })
  if (!parts.length) parts.push({ type: 'text', value: text })
  return parts
}

export function parseBold(text) {
  const segments = []
  const re = /\*\*(.*?)\*\*/g
  let last = 0, m
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) segments.push({ bold: false, text: text.slice(last, m.index) })
    segments.push({ bold: true, text: m[1] })
    last = m.index + m[0].length
  }
  if (last < text.length) segments.push({ bold: false, text: text.slice(last) })
  return segments
}

export const SUGGESTIONS = [
  { icon: '⚡', text: 'Explain how neural networks actually learn' },
  { icon: '🔨', text: 'Write a Python REST API with FastAPI'       },
  { icon: '💡', text: 'Give me 10 original startup ideas for 2025' },
  { icon: '📄', text: 'Help me write a cold outreach email'        },
  { icon: '🧠', text: 'What is the transformer architecture?'       },
  { icon: '🚀', text: 'How do I deploy a Next.js app to Vercel?'   },
]