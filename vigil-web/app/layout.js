import './globals.css'

export const metadata = {
  title: 'VIGIL — AI that never sleeps',
  description: 'A next-generation AI assistant.',
}

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  )
}
