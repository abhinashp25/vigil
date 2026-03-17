import Groq from 'groq-sdk'

const groq = new Groq({ apiKey: process.env.GROQ_API_KEY })

const SYSTEM = `You are VIGIL — a world-class AI assistant that is precise, thoughtful, and direct.
- Use triple backtick code blocks with the language name for all code
- Use **bold** for key terms  
- Keep responses focused and genuinely helpful`

export async function POST(request) {
  try {
    const { messages } = await request.json()
    const encoder = new TextEncoder()
    const stream  = new TransformStream()
    const writer  = stream.writable.getWriter()

    ;(async () => {
      try {
        const completion = await groq.chat.completions.create({
          model:      'llama-3.3-70b-versatile',
          messages:   [{ role: 'system', content: SYSTEM }, ...messages.map(m => ({ role: m.role, content: m.content }))],
          stream:     true,
          max_tokens: 2048,
        })
        for await (const chunk of completion) {
          const text = chunk.choices[0]?.delta?.content || ''
          if (text) await writer.write(encoder.encode(`data: ${JSON.stringify({ text })}\n\n`))
        }
        await writer.write(encoder.encode('data: [DONE]\n\n'))
      } catch (err) {
        await writer.write(encoder.encode(`data: ${JSON.stringify({ error: err.message })}\n\n`))
      } finally {
        await writer.close()
      }
    })()

    return new Response(stream.readable, {
      headers: { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' },
    })
  } catch (err) {
    return new Response(JSON.stringify({ error: err.message }), { status: 500 })
  }
}