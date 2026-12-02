import { useQueryClient } from '@tanstack/react-query'
import { AlertTriangle, FileAudio, Lock, UploadCloud, X } from 'lucide-react'
import { useId, useRef, useState, type ChangeEvent, type DragEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { useNavigate } from 'react-router-dom'
import { errorMessage } from '../api/errors'
import { ApiError } from '../api/http'
import { useAuth } from '../auth/AuthContext'
import { formatBytes, formatDuration, formatMinutes } from '../ui/format'
import { readAudioDuration } from './audio'
import { JOBS_KEY } from './jobsApi'
import { uploadJob } from './uploadJob'
import { ACCEPT, MAX_AUDIO_MINUTES, MAX_UPLOAD_MB, checkDuration, checkFile, stem, type RuleViolation } from './uploadRules'
import './user.css'

type Lang = 'en' | 'ru' | 'kk'
type Mode = 'filtered' | 'baseline' | 'both'
const LANGS: Lang[] = ['en', 'ru', 'kk']
const MODES: Mode[] = ['filtered', 'baseline', 'both']

export default function UploadPage() {
  const { t, i18n } = useTranslation()
  const { user, refresh } = useAuth()
  const navigate = useNavigate()
  const qc = useQueryClient()
  const inputId = useId()
  const abortRef = useRef<AbortController | null>(null)

  const uiLang = (i18n.resolvedLanguage ?? 'en').slice(0, 2)
  const [file, setFile] = useState<File | null>(null)
  const [duration, setDuration] = useState<number | null | undefined>(undefined) // undefined = still reading
  const [violation, setViolation] = useState<RuleViolation | null>(null)
  const [dragging, setDragging] = useState(false)
  const [title, setTitle] = useState('')
  const [lang, setLang] = useState<Lang>((LANGS as string[]).includes(uiLang) ? (uiLang as Lang) : 'en')
  const [mode, setMode] = useState<Mode>('filtered')
  const [threshold, setThreshold] = useState(2)
  const [progress, setProgress] = useState<number | null>(null) // null = not uploading
  const [serverError, setServerError] = useState<string | null>(null)

  const plan = user?.plan
  const compareAllowed = plan?.compare_mode_allowed ?? false
  const uploading = progress !== null

  const selectFile = (f: File | null) => {
    setServerError(null)
    setFile(null)
    setDuration(undefined)
    setViolation(null)
    if (!f) return
    const bad = checkFile(f)
    setFile(f)
    if (bad) {
      setViolation(bad)
      return
    }
    void readAudioDuration(f).then((d) => {
      setDuration(d)
      setViolation(checkDuration(d))
    })
  }

  const onInput = (e: ChangeEvent<HTMLInputElement>) => {
    selectFile(e.target.files?.[0] ?? null)
    e.target.value = '' // allow re-selecting the same file
  }
  const onDrop = (e: DragEvent) => {
    e.preventDefault()
    setDragging(false)
    if (!uploading) selectFile(e.dataTransfer.files?.[0] ?? null)
  }

  // Non-blocking hints from the user's plan; the server is authoritative and replies with the same error codes.
  const planWarning = (() => {
    if (!user || !plan || duration == null || violation) return null
    const minutes = duration / 60
    if (minutes > plan.max_file_minutes) return t('errors.file_too_long_for_plan', { max_file_minutes: plan.max_file_minutes })
    if (minutes > user.minutes_left)
      return t('errors.quota_exceeded', {
        minutes_used: formatMinutes(user.minutes_used), monthly_minutes: plan.monthly_minutes, minutes_left: formatMinutes(user.minutes_left),
      })
    return null
  })()

  const canSubmit = !!file && !violation && !uploading && duration !== undefined

  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!file || !canSubmit) return
    setServerError(null)
    const form = new FormData()
    form.append('file', file)
    form.append('lang', lang)
    form.append('mode', mode)
    if (title.trim()) form.append('title', title.trim())
    form.append('threshold', String(threshold))
    if (duration != null) form.append('duration_sec', String(duration))
    const ctrl = new AbortController()
    abortRef.current = ctrl
    setProgress(0)
    try {
      const { job_id } = await uploadJob(form, setProgress, ctrl.signal)
      void refresh() // minutes used / left changed
      void qc.invalidateQueries({ queryKey: JOBS_KEY })
      navigate(`/jobs/${job_id}`)
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) setServerError(errorMessage(t, err instanceof ApiError ? err : null))
      setProgress(null)
    } finally {
      abortRef.current = null
    }
  }

  const showThreshold = mode !== 'baseline'
  const percent = Math.round((progress ?? 0) * 100)

  return (
    <div className="upload">
      <div>
        <h1>{t('upload.title')}</h1>
        <p className="muted" style={{ marginTop: 6 }}>{t('upload.subtitle', { minutes: MAX_AUDIO_MINUTES })}</p>
      </div>

      <form className="card upload-card" onSubmit={submit} noValidate>
        <input id={inputId} className="sr-only upload-input" type="file" accept={ACCEPT} onChange={onInput} disabled={uploading} />

        {!file ? (
          <label
            htmlFor={inputId}
            className={`upload-drop ${dragging ? 'dragging' : ''}`}
            onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
          >
            <span className="upload-drop-icon"><UploadCloud size={30} aria-hidden /></span>
            <strong>{dragging ? t('upload.dropActive') : t('upload.dropTitle')}</strong>
            <span className="muted">{t('upload.dropOr')}</span>
            <span className="btn btn-sm" aria-hidden>{t('upload.browse')}</span>
            <span className="faint upload-hint">{t('upload.dropHint', { mb: MAX_UPLOAD_MB, minutes: MAX_AUDIO_MINUTES })}</span>
          </label>
        ) : (
          <div className="upload-file">
            <span className="upload-file-icon"><FileAudio size={26} aria-hidden /></span>
            <div className="upload-file-info">
              <strong className="upload-file-name">{file.name}</strong>
              <span className="muted" style={{ fontSize: 13.5 }}>
                {formatBytes(file.size)} ·{' '}
                {duration === undefined && !violation ? t('upload.reading')
                  : duration == null ? t('upload.durationUnknown')
                  : `${t('upload.duration')}: ${formatDuration(duration)}`}
              </span>
            </div>
            <label htmlFor={inputId} className={`btn btn-sm ${uploading ? 'disabled' : ''}`} aria-disabled={uploading}>{t('upload.replace')}</label>
            <button type="button" className="btn btn-sm btn-icon btn-ghost" onClick={() => selectFile(null)} disabled={uploading} aria-label={t('upload.remove')}>
              <X size={18} aria-hidden />
            </button>
          </div>
        )}

        {violation && (
          <div className="alert alert-danger" role="alert">{t(`errors.${violation.code}`, violation.details ?? {})}</div>
        )}
        {planWarning && (
          <div className="alert alert-warning" role="status">
            <AlertTriangle size={16} aria-hidden style={{ verticalAlign: -3, marginRight: 6 }} />
            <strong>{t('upload.planWarningTitle')}: </strong>{planWarning}
          </div>
        )}

        <div className="upload-grid">
          <div className="field">
            <label htmlFor="upload-title">{t('upload.fieldTitle')}</label>
            <input
              id="upload-title" className="input" value={title} maxLength={300} disabled={uploading}
              placeholder={file ? stem(file.name) : t('upload.titlePlaceholder')} onChange={(e) => setTitle(e.target.value)}
            />
          </div>

          <fieldset className="upload-fieldset" disabled={uploading}>
            <legend className="label">{t('upload.language')}</legend>
            <div className="upload-pills">
              {LANGS.map((l) => (
                <label key={l} className={`upload-pill ${lang === l ? 'selected' : ''}`}>
                  <input type="radio" name="lang" value={l} checked={lang === l} onChange={() => setLang(l)} className="sr-only" />
                  <span>{t(`lang.${l}`)}</span>
                </label>
              ))}
            </div>
          </fieldset>
        </div>

        <fieldset className="upload-fieldset" disabled={uploading}>
          <legend className="label">{t('upload.mode')}</legend>
          <div className="upload-modes">
            {MODES.map((m) => {
              const locked = m === 'both' && !compareAllowed
              return (
                <label key={m} className={`upload-mode ${mode === m ? 'selected' : ''} ${locked ? 'locked' : ''}`}>
                  <input
                    type="radio" name="mode" value={m} checked={mode === m} disabled={locked}
                    onChange={() => setMode(m)} className="sr-only"
                  />
                  <span className="upload-mode-name">{t(`mode.${m}`)}{locked && <Lock size={14} aria-hidden />}</span>
                  <span className="muted upload-mode-text">{t(`upload.modeText.${m}`)}</span>
                  {locked && <span className="badge badge-warning">{t('upload.compareLocked')}</span>}
                </label>
              )
            })}
          </div>
        </fieldset>

        {showThreshold && (
          <div className="field">
            <label htmlFor="upload-threshold">{t('upload.threshold')}: <strong>{threshold}</strong></label>
            <input
              id="upload-threshold" type="range" min={0} max={4} step={1} value={threshold} disabled={uploading}
              onChange={(e) => setThreshold(Number(e.target.value))} className="upload-range"
              aria-valuetext={String(threshold)}
            />
            <div className="upload-ticks" aria-hidden>{[0, 1, 2, 3, 4].map((n) => <span key={n}>{n}</span>)}</div>
            <span className="muted" style={{ fontSize: 13 }}>{t('upload.thresholdHelp', { score: threshold })}</span>
          </div>
        )}

        {serverError && <div className="alert alert-danger" role="alert">{serverError}</div>}

        {uploading && (
          <div aria-live="polite">
            <div className="row" style={{ justifyContent: 'space-between', fontSize: 14, marginBottom: 6 }}>
              <span>{percent >= 100 ? t('upload.finishing') : t('upload.uploading', { percent })}</span>
              <button type="button" className="btn btn-sm btn-ghost" onClick={() => abortRef.current?.abort()}>{t('upload.cancelUpload')}</button>
            </div>
            <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent}><span style={{ width: `${percent}%` }} /></div>
          </div>
        )}

        <div className="upload-actions">
          {user && plan && (
            <span className="muted upload-usage">
              {t('upload.usage', { left: formatMinutes(user.minutes_left), max: plan.max_file_minutes, plan: plan.name })}
            </span>
          )}
          <button type="submit" className="btn btn-primary btn-lg" disabled={!canSubmit}>{t('upload.start')}</button>
        </div>
      </form>
    </div>
  )
}
