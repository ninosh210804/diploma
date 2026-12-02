import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ApiError } from '../../api/http'
import { uploadJob } from '../uploadJob'

type Sent = { method: string; url: string; headers: Record<string, string>; body: unknown }

/** Minimal XMLHttpRequest stand-in: records the PUT and answers with `status`. */
function installFakeXhr(status: number, sent: Sent[]) {
  class FakeXhr {
    upload: { onprogress: ((e: { lengthComputable: boolean; loaded: number; total: number }) => void) | null } = { onprogress: null }
    onload: (() => void) | null = null
    onerror: (() => void) | null = null
    onabort: (() => void) | null = null
    status = 0
    statusText = ''
    private req: Sent = { method: '', url: '', headers: {}, body: null }
    open(method: string, url: string) {
      this.req.method = method
      this.req.url = url
    }
    setRequestHeader(k: string, v: string) {
      this.req.headers[k] = v
    }
    abort() {
      this.onabort?.()
    }
    send(body: unknown) {
      this.req.body = body
      sent.push(this.req)
      setTimeout(() => {
        this.upload.onprogress?.({ lengthComputable: true, loaded: 50, total: 100 })
        this.status = status
        this.onload?.()
      }, 0)
    }
  }
  vi.stubGlobal('XMLHttpRequest', FakeXhr)
}

function makeForm(extra: Record<string, string> = {}) {
  const form = new FormData()
  form.append('file', new File(['abc'], 'talk.mp3', { type: 'audio/mpeg' }))
  form.append('lang', 'kk')
  form.append('mode', 'both')
  form.append('threshold', '3')
  for (const [k, v] of Object.entries(extra)) form.append(k, v)
  return form
}

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })

describe('uploadJob (direct upload to storage)', () => {
  let fetchMock: ReturnType<typeof vi.fn>
  let sent: Sent[]

  beforeEach(() => {
    sent = []
    fetchMock = vi.fn()
    vi.stubGlobal('fetch', fetchMock)
  })
  afterEach(() => vi.unstubAllGlobals())

  it('presigns, PUTs the file to storage, then creates the job', async () => {
    installFakeXhr(200, sent)
    fetchMock
      .mockResolvedValueOnce(json(200, { upload_url: 'https://r2.test/put?sig=1', upload_key: 'audio/u/j.mp3', expires_in: 60 }))
      .mockResolvedValueOnce(json(202, { job_id: 'j' }))
    const progress: number[] = []

    const res = await uploadJob(makeForm({ title: 'Talk', duration_sec: '61.5' }), (f) => progress.push(f))

    expect(res).toEqual({ job_id: 'j' })
    const [presignUrl, presignInit] = fetchMock.mock.calls[0]
    expect(presignUrl).toBe('/api/jobs/upload-url')
    expect(JSON.parse(presignInit.body)).toEqual({ filename: 'talk.mp3', size: 3, duration_sec: 61.5, mode: 'both' })
    expect(sent).toHaveLength(1)
    expect(sent[0]).toMatchObject({ method: 'PUT', url: 'https://r2.test/put?sig=1', headers: { 'Content-Type': 'audio/mpeg' } })
    const [createUrl, createInit] = fetchMock.mock.calls[1]
    expect(createUrl).toBe('/api/jobs/from-upload')
    expect(JSON.parse(createInit.body)).toEqual({
      upload_key: 'audio/u/j.mp3', filename: 'talk.mp3', lang: 'kk', mode: 'both', title: 'Talk', threshold: 3, duration_sec: 61.5,
    })
    expect(progress).toEqual([0.5, 1])
  })

  it('stops before uploading when the API refuses the file', async () => {
    installFakeXhr(200, sent)
    fetchMock.mockResolvedValueOnce(json(403, { code: 'quota_exceeded', message: 'no', details: { minutes_left: 5 } }))

    await expect(uploadJob(makeForm(), () => {})).rejects.toMatchObject({ code: 'quota_exceeded', status: 403 })
    expect(sent).toHaveLength(0)
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it('reports a failed storage PUT as storage_unavailable and does not create the job', async () => {
    installFakeXhr(403, sent)
    fetchMock.mockResolvedValueOnce(json(200, { upload_url: 'https://r2.test/put', upload_key: 'k', expires_in: 60 }))

    const err = await uploadJob(makeForm(), () => {}).catch((e) => e)
    expect(err).toBeInstanceOf(ApiError)
    expect(err.code).toBe('storage_unavailable')
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it('turns an aborted request into AbortError', async () => {
    const ctrl = new AbortController()
    fetchMock.mockImplementationOnce(() => {
      ctrl.abort()
      return Promise.reject(new DOMException('Aborted', 'AbortError'))
    })
    await expect(uploadJob(makeForm(), () => {}, ctrl.signal)).rejects.toMatchObject({ name: 'AbortError' })
  })
})
