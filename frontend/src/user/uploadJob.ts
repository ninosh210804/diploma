import { api, ApiError, type Schemas } from '../api/http'

type UploadTicket = Schemas['UploadUrlOut']

/**
 * Create a job from the upload form. The audio goes straight from the browser to object storage (R2 in production,
 * MinIO locally), because serverless hosting caps request bodies at a few MB:
 *   1. POST /api/jobs/upload-url   -> presigned PUT URL (also fails early on size / plan limits)
 *   2. PUT the file to that URL     -> real progress via XHR (fetch can't report upload progress)
 *   3. POST /api/jobs/from-upload   -> the API checks the stored file and queues the job
 *
 * `form` carries file, lang, mode, title?, threshold and duration_sec? (seconds measured in the browser).
 * Rejects with ApiError ({code,message,details}); aborting rejects with a DOMException 'AbortError'.
 */
export async function uploadJob(
  form: FormData,
  onProgress: (fraction: number) => void,
  signal?: AbortSignal,
): Promise<Schemas['JobCreated']> {
  const file = form.get('file') as File
  const str = (k: string) => {
    const v = form.get(k)
    return typeof v === 'string' && v !== '' ? v : undefined
  }
  const duration = str('duration_sec') !== undefined ? Number(str('duration_sec')) : undefined
  const durationSec = duration !== undefined && Number.isFinite(duration) && duration > 0 ? duration : undefined

  // api() reports an aborted fetch as network_error; the page expects AbortError to stay silent on cancel
  const guard = async <T,>(p: Promise<T>): Promise<T> => {
    try {
      return await p
    } catch (err) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
      throw err
    }
  }

  const ticket = await guard(api<UploadTicket>('/api/jobs/upload-url', {
    method: 'POST',
    signal,
    json: { filename: file.name, size: file.size, duration_sec: durationSec, mode: str('mode') },
  }))
  await putFile(ticket.upload_url, file, onProgress, signal)
  return guard(api<Schemas['JobCreated']>('/api/jobs/from-upload', {
    method: 'POST',
    signal,
    json: {
      upload_key: ticket.upload_key,
      filename: file.name,
      lang: str('lang'),
      mode: str('mode'),
      title: str('title'),
      threshold: Number(str('threshold') ?? 2),
      duration_sec: durationSec,
    },
  }))
}

/** PUT the file to a presigned storage URL, reporting progress. */
export function putFile(url: string, file: File, onProgress: (fraction: number) => void, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Aborted', 'AbortError'))
      return
    }
    const xhr = new XMLHttpRequest()
    xhr.open('PUT', url)
    xhr.setRequestHeader('Content-Type', file.type || 'application/octet-stream')
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress(e.loaded / e.total)
    }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        onProgress(1)
        resolve()
      } else {
        // storage errors are XML, not our {code,message} shape
        reject(new ApiError(xhr.status, 'storage_unavailable', xhr.statusText || `HTTP ${xhr.status}`))
      }
    }
    // a CORS rule missing on the bucket also lands here (the browser hides the response)
    xhr.onerror = () => reject(new ApiError(0, 'storage_unavailable', 'Upload to storage failed'))
    xhr.onabort = () => reject(new DOMException('Aborted', 'AbortError'))
    signal?.addEventListener('abort', () => xhr.abort())
    xhr.send(file)
  })
}
