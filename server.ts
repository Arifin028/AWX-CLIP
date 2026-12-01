import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import fs from 'fs';
import path from 'path';
import multer from 'multer';
import { createServer as createViteServer } from 'vite';
import {
  clampExportResolution,
  cutPreviewClip,
  extractThumbnail,
  probeVideo,
} from './server/ffmpeg';
import {
  clampClipDurationRange,
  renderClipToVerifiedMp4,
  runFullAiPipeline,
} from './server/geminiPipeline';
import { runMandatoryRealWorldTests } from './server/realWorldTests';
import {
  createId,
  DIRS,
  ensureStorageDirs,
  getProject,
  getTestingReport,
  listProjects,
  safeResolve,
  sanitizeId,
  saveProject,
  updateProject,
} from './server/storage';
import { inspectYouTubeUrl } from './server/youtube';
import { downloadAuthorizedYouTubeVideo } from './server/youtubeDownload';
import type {
  GeneratedClip,
  ReframeMode,
  SubtitleSegment,
  SubtitleStyle,
} from './src/types';

ensureStorageDirs();

const app = express();
app.use(express.json({ limit: '10mb' }));

// Allowed video extensions and mime types
const ALLOWED_EXTS = new Set(['.mp4', '.mov', '.webm', '.mkv', '.m4v']);

function normalizeExt(filename: string, mimetype?: string): string {
  const ext = path.extname(filename).toLowerCase();
  if (ALLOWED_EXTS.has(ext)) return ext;
  if (mimetype?.includes('quicktime')) return '.mov';
  if (mimetype?.includes('webm')) return '.webm';
  if (mimetype?.includes('matroska')) return '.mkv';
  return '.mp4';
}

const uploadSingle = multer({
  dest: DIRS.chunks,
  limits: { fileSize: 1024 * 1024 * 1024 }, // 1 GB max
});

const uploadChunk = multer({
  dest: DIRS.chunks,
  limits: { fileSize: 32 * 1024 * 1024 }, // 32 MB per chunk
});

const ALLOWED_SUBTITLE_STYLES: SubtitleStyle[] = [
  'viral_highlight',
  'cyan_modern',
  'classic_clean',
];

function sanitizeSubtitleStyle(raw: unknown): SubtitleStyle {
  return ALLOWED_SUBTITLE_STYLES.includes(raw as SubtitleStyle)
    ? (raw as SubtitleStyle)
    : 'viral_highlight';
}

function sanitizeAspectRatio(raw: unknown): '9:16' | '16:9' {
  return raw === '16:9' ? '16:9' : '9:16';
}

// Active chunked upload sessions (stored in memory + chunks on disk)
const chunkSessions = new Map<
  string,
  {
    uploadId: string;
    filename: string;
    totalChunks: number;
    receivedChunks: Set<number>;
    sourceType: 'upload' | 'youtube_fallback_upload';
    youtubeReferenceUrl?: string;
    preferredResolution: number;
    preferredAspectRatio: '9:16' | '16:9';
    preferredSubtitleStyle: SubtitleStyle;
    preferredMinClipDuration: number;
    preferredMaxClipDuration: number;
    createdAt: number;
  }
>();

async function finalizeUploadedVideo(params: {
  tempFilePath: string;
  originalFilename: string;
  mimetype?: string;
  sourceType: 'upload' | 'youtube_fallback_upload';
  youtubeReferenceUrl?: string;
  preferredResolution?: number;
  preferredAspectRatio?: '9:16' | '16:9';
  preferredSubtitleStyle?: SubtitleStyle;
  preferredMinClipDuration?: number;
  preferredMaxClipDuration?: number;
}) {
  const projectId = createId('proj');
  const ext = normalizeExt(params.originalFilename, params.mimetype);
  const storedFilename = `${projectId}${ext}`;
  const finalVideoPath = safeResolve(DIRS.uploads, storedFilename);

  fs.renameSync(params.tempFilePath, finalVideoPath);

  let probe;
  try {
    probe = await probeVideo(finalVideoPath);
  } catch (err) {
    fs.rmSync(finalVideoPath, { force: true });
    throw err;
  }

  const thumbFilename = `${projectId}.jpg`;
  const thumbPath = safeResolve(DIRS.thumbs, thumbFilename);
  await extractThumbnail(
    finalVideoPath,
    thumbPath,
    Math.min(1.5, Math.max(0.2, probe.duration * 0.15)),
  ).catch(() => undefined);

  const cleanTitle = path
    .basename(params.originalFilename, path.extname(params.originalFilename))
    .replace(/[_-]+/g, ' ')
    .trim();

  const durRange = clampClipDurationRange(
    params.preferredMinClipDuration,
    params.preferredMaxClipDuration,
  );

  const project = saveProject({
    id: projectId,
    title: cleanTitle || 'Proyek Video Baru',
    originalFilename: params.originalFilename,
    sourceType: params.sourceType,
    youtubeReferenceUrl: params.youtubeReferenceUrl,
    preferredResolution: clampExportResolution(params.preferredResolution),
    preferredAspectRatio: sanitizeAspectRatio(params.preferredAspectRatio),
    preferredSubtitleStyle: sanitizeSubtitleStyle(params.preferredSubtitleStyle),
    preferredMinClipDuration: durRange.minSec,
    preferredMaxClipDuration: durRange.maxSec,
    createdAt: new Date().toISOString(),
    videoUrl: `/api/media/uploads/${storedFilename}`,
    thumbnailUrl: fs.existsSync(thumbPath)
      ? `/api/media/thumbs/${thumbFilename}`
      : '',
    probe,
    stage: 'uploaded',
    stageMessage: 'Video berhasil diunggah dan terverifikasi. Siap diproses AI.',
    progressPercent: 5,
    subtitles: [],
    clips: [],
  });

  return project;
}

// 1. Chunked Upload API (optimized for large gallery & desktop videos)
app.post('/api/videos/upload-init', (req: Request, res: Response) => {
  try {
    const {
      filename,
      totalChunks,
      sourceType,
      youtubeReferenceUrl,
      preferredResolution,
      preferredAspectRatio,
      preferredSubtitleStyle,
      preferredMinClipDuration,
      preferredMaxClipDuration,
    } = req.body as {
      filename?: string;
      totalChunks?: number;
      sourceType?: 'upload' | 'youtube_fallback_upload';
      youtubeReferenceUrl?: string;
      preferredResolution?: number;
      preferredAspectRatio?: '9:16' | '16:9';
      preferredSubtitleStyle?: SubtitleStyle;
      preferredMinClipDuration?: number;
      preferredMaxClipDuration?: number;
    };

    if (!filename || !totalChunks || totalChunks < 1 || totalChunks > 500) {
      res.status(400).json({ error: 'Parameter inisialisasi unggahan tidak valid.' });
      return;
    }

    const uploadId = createId('upl');
    const sessionDir = safeResolve(DIRS.chunks, uploadId);
    fs.mkdirSync(sessionDir, { recursive: true });
    const durRange = clampClipDurationRange(
      preferredMinClipDuration,
      preferredMaxClipDuration,
    );

    chunkSessions.set(uploadId, {
      uploadId,
      filename: path.basename(filename),
      totalChunks,
      receivedChunks: new Set<number>(),
      sourceType:
        sourceType === 'youtube_fallback_upload'
          ? 'youtube_fallback_upload'
          : 'upload',
      youtubeReferenceUrl:
        typeof youtubeReferenceUrl === 'string' ? youtubeReferenceUrl : undefined,
      preferredResolution: clampExportResolution(preferredResolution),
      preferredAspectRatio: sanitizeAspectRatio(preferredAspectRatio),
      preferredSubtitleStyle: sanitizeSubtitleStyle(preferredSubtitleStyle),
      preferredMinClipDuration: durRange.minSec,
      preferredMaxClipDuration: durRange.maxSec,
      createdAt: Date.now(),
    });

    res.json({ uploadId });
  } catch (err) {
    res.status(500).json({
      error: err instanceof Error ? err.message : 'Gagal memulai unggahan.',
    });
  }
});

app.post(
  '/api/videos/upload-chunk',
  uploadChunk.single('chunk'),
  (req: Request, res: Response) => {
    try {
      const uploadId = sanitizeId(String(req.body.uploadId ?? ''));
      const chunkIndex = Number(req.body.chunkIndex);
      const session = chunkSessions.get(uploadId);

      if (!session || !req.file) {
        if (req.file) fs.rmSync(req.file.path, { force: true });
        res.status(400).json({ error: 'Sesi unggahan atau potongan berkas tidak ditemukan.' });
        return;
      }

      if (
        !Number.isInteger(chunkIndex) ||
        chunkIndex < 0 ||
        chunkIndex >= session.totalChunks
      ) {
        fs.rmSync(req.file.path, { force: true });
        res.status(400).json({ error: 'Indeks potongan tidak valid.' });
        return;
      }

      const sessionDir = safeResolve(DIRS.chunks, uploadId);
      const chunkPath = safeResolve(sessionDir, `part_${chunkIndex}`);
      fs.renameSync(req.file.path, chunkPath);
      session.receivedChunks.add(chunkIndex);

      res.json({
        uploadId,
        chunkIndex,
        receivedCount: session.receivedChunks.size,
        totalChunks: session.totalChunks,
      });
    } catch (err) {
      if (req.file) fs.rmSync(req.file.path, { force: true });
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Gagal menyimpan potongan video.',
      });
    }
  },
);

app.post('/api/videos/upload-complete', async (req: Request, res: Response) => {
  try {
    const uploadId = sanitizeId(String(req.body.uploadId ?? ''));
    const session = chunkSessions.get(uploadId);

    if (!session) {
      res.status(404).json({ error: 'Sesi unggahan tidak ditemukan.' });
      return;
    }

    if (session.receivedChunks.size !== session.totalChunks) {
      res.status(400).json({
        error: `Potongan video belum lengkap (${session.receivedChunks.size}/${session.totalChunks}).`,
      });
      return;
    }

    const sessionDir = safeResolve(DIRS.chunks, uploadId);
    const mergedPath = safeResolve(DIRS.chunks, `${uploadId}_merged.tmp`);
    const writeStream = fs.createWriteStream(mergedPath);

    for (let i = 0; i < session.totalChunks; i++) {
      const partPath = safeResolve(sessionDir, `part_${i}`);
      const buf = fs.readFileSync(partPath);
      writeStream.write(buf);
    }

    await new Promise<void>((resolve, reject) => {
      writeStream.end(() => resolve());
      writeStream.on('error', reject);
    });

    fs.rmSync(sessionDir, { recursive: true, force: true });
    chunkSessions.delete(uploadId);

    const project = await finalizeUploadedVideo({
      tempFilePath: mergedPath,
      originalFilename: session.filename,
      sourceType: session.sourceType,
      youtubeReferenceUrl: session.youtubeReferenceUrl,
      preferredResolution: session.preferredResolution,
      preferredAspectRatio: session.preferredAspectRatio,
      preferredSubtitleStyle: session.preferredSubtitleStyle,
      preferredMinClipDuration: session.preferredMinClipDuration,
      preferredMaxClipDuration: session.preferredMaxClipDuration,
    });

    res.json({ project });
  } catch (err) {
    res.status(400).json({
      error:
        err instanceof Error
          ? err.message
          : 'Gagal menggabungkan dan memvalidasi video.',
    });
  }
});

app.delete('/api/videos/upload-cancel/:uploadId', (req: Request, res: Response) => {
  try {
    const uploadId = sanitizeId(String(req.params.uploadId));
    chunkSessions.delete(uploadId);
    const sessionDir = safeResolve(DIRS.chunks, uploadId);
    fs.rmSync(sessionDir, { recursive: true, force: true });
    res.json({ ok: true });
  } catch {
    res.json({ ok: true });
  }
});

// Standard single-shot upload fallback
app.post(
  '/api/videos/upload',
  uploadSingle.single('video'),
  async (req: Request, res: Response) => {
    try {
      if (!req.file) {
        res.status(400).json({ error: 'Berkas video tidak ditemukan.' });
        return;
      }

      const project = await finalizeUploadedVideo({
        tempFilePath: req.file.path,
        originalFilename: req.file.originalname,
        mimetype: req.file.mimetype,
        sourceType:
          req.body?.sourceType === 'youtube_fallback_upload'
            ? 'youtube_fallback_upload'
            : 'upload',
        youtubeReferenceUrl:
          typeof req.body?.youtubeReferenceUrl === 'string'
            ? req.body.youtubeReferenceUrl
            : undefined,
        preferredResolution: req.body?.preferredResolution
          ? Number(req.body.preferredResolution)
          : undefined,
        preferredAspectRatio: sanitizeAspectRatio(req.body?.preferredAspectRatio),
        preferredSubtitleStyle: sanitizeSubtitleStyle(req.body?.preferredSubtitleStyle),
        preferredMinClipDuration: req.body?.preferredMinClipDuration
          ? Number(req.body.preferredMinClipDuration)
          : undefined,
        preferredMaxClipDuration: req.body?.preferredMaxClipDuration
          ? Number(req.body.preferredMaxClipDuration)
          : undefined,
      });

      res.json({ project });
    } catch (err) {
      if (req.file && fs.existsSync(req.file.path)) {
        fs.rmSync(req.file.path, { force: true });
      }
      res.status(400).json({
        error:
          err instanceof Error
            ? err.message
            : 'Berkas video tidak valid atau gagal diproses.',
      });
    }
  },
);

// 2. YouTube URL inspection and authorized server-side source processing
app.post('/api/youtube/inspect', async (req: Request, res: Response) => {
  try {
    const url = String(req.body?.url ?? '').trim();
    if (!url) {
      res.status(400).json({ error: 'Silakan masukkan tautan YouTube.' });
      return;
    }
    const result = await inspectYouTubeUrl(url);
    res.json(result);
  } catch (err) {
    res.status(500).json({
      error:
        err instanceof Error
          ? err.message
          : 'Gagal memeriksa tautan YouTube.',
    });
  }
});

app.post('/api/youtube/process', async (req: Request, res: Response) => {
  try {
    const url = String(req.body?.url ?? '').trim();
    if (!url) {
      res.status(400).json({ error: 'Silakan masukkan tautan YouTube.' });
      return;
    }

    const preferredResolution = clampExportResolution(req.body?.preferredResolution);
    const preferredAspectRatio = sanitizeAspectRatio(req.body?.preferredAspectRatio);
    const preferredSubtitleStyle = sanitizeSubtitleStyle(req.body?.preferredSubtitleStyle);
    const durRange = clampClipDurationRange(
      req.body?.preferredMinClipDuration,
      req.body?.preferredMaxClipDuration,
    );
    const inspected = await inspectYouTubeUrl(url);
    if (!inspected.valid || !inspected.normalizedUrl || !inspected.videoId) {
      res.status(400).json({ error: inspected.restrictionReason || 'Tautan YouTube tidak valid.' });
      return;
    }

    const projectId = createId('yt');
    const project = saveProject({
      id: projectId,
      title: inspected.title || `YouTube (${inspected.videoId})`,
      originalFilename: `youtube_${inspected.videoId}.mp4`,
      sourceType: 'youtube_direct',
      hasLocalVideoFile: false,
      youtubeReferenceUrl: inspected.normalizedUrl,
      youtubeVideoId: inspected.videoId,
      youtubeEmbedUrl: inspected.embedUrl,
      preferredResolution,
      preferredAspectRatio,
      preferredSubtitleStyle,
      preferredMinClipDuration: durRange.minSec,
      preferredMaxClipDuration: durRange.maxSec,
      createdAt: new Date().toISOString(),
      videoUrl: '',
      thumbnailUrl: inspected.thumbnailUrl || '',
      probe: {
        duration: inspected.durationSeconds ?? 0,
        width: 1280,
        height: 720,
        fps: 30,
        videoCodec: 'pending-download',
        audioCodec: 'unknown',
        hasAudio: true,
        bitRate: 0,
        sizeBytes: 0,
      },
      stage: 'preprocessing',
      stageMessage: 'Mengambil video dari URL YouTube ke server untuk diproses...',
      progressPercent: 5,
      subtitles: [],
      clips: [],
    });

    activePipelines.add(projectId);
    void (async () => {
      let downloadedPath: string | undefined;
      try {
        updateProject(projectId, (p) => ({
          ...p,
          stage: 'preprocessing',
          stageMessage: 'Mengunduh sumber video yang Anda miliki/berizin ke server...',
          progressPercent: 8,
        }));
        downloadedPath = await downloadAuthorizedYouTubeVideo(
          inspected.normalizedUrl!,
          projectId,
          preferredResolution,
        );
        const probe = await probeVideo(downloadedPath);
        const storedFilename = path.basename(downloadedPath);
        updateProject(projectId, (p) => ({
          ...p,
          originalFilename: storedFilename,
          hasLocalVideoFile: true,
          videoUrl: `/api/media/uploads/${storedFilename}`,
          probe,
          stage: 'preprocessing',
          stageMessage: 'Video berhasil diambil. Memulai analisis AI dan pembuatan klip...',
          progressPercent: 15,
        }));
        await runFullAiPipeline(projectId, downloadedPath);
      } catch (err) {
        console.error(`YouTube URL pipeline error for ${projectId}:`, err);
        updateProject(projectId, (p) => ({
          ...p,
          stage: 'error',
          stageMessage: 'Pemrosesan URL YouTube gagal.',
          errorMessage: err instanceof Error ? err.message : 'Gagal mengambil atau memproses video.',
        }));
        if (downloadedPath && fs.existsSync(downloadedPath)) {
          fs.rmSync(downloadedPath, { force: true });
        }
      } finally {
        activePipelines.delete(projectId);
      }
    })();

    res.json({ project });
  } catch (err) {
    res.status(500).json({
      error: err instanceof Error ? err.message : 'Gagal memulai pemrosesan URL YouTube.',
    });
  }
});

// 3. Projects & Unified AI Pipeline API
app.get('/api/projects', (_req: Request, res: Response) => {
  res.json({ projects: listProjects() });
});

app.get('/api/projects/:id', (req: Request, res: Response) => {
  try {
    const project = getProject(String(req.params.id));
    if (!project) {
      res.status(404).json({ error: 'Proyek video tidak ditemukan.' });
      return;
    }
    res.json({ project });
  } catch (err) {
    res.status(400).json({ error: (err as Error).message });
  }
});

const activePipelines = new Set<string>();

app.post('/api/projects/:id/process', (req: Request, res: Response) => {
  try {
    const id = sanitizeId(String(req.params.id));
    const project = getProject(id);
    if (!project) {
      res.status(404).json({ error: 'Proyek tidak ditemukan.' });
      return;
    }

    if (activePipelines.has(id)) {
      res.json({ project, started: false });
      return;
    }

    if (project.sourceType === 'youtube_direct' && !project.hasLocalVideoFile && project.youtubeReferenceUrl) {
      activePipelines.add(id);
      const startedProject = updateProject(id, (p) => ({
        ...p,
        stage: 'preprocessing',
        stageMessage: 'Mengulang pengambilan video dari URL YouTube...',
        progressPercent: 5,
        errorMessage: undefined,
      }));
      void (async () => {
        let downloadedPath: string | undefined;
        try {
          downloadedPath = await downloadAuthorizedYouTubeVideo(
            project.youtubeReferenceUrl!,
            id,
            project.preferredResolution ?? 1080,
          );
          const probe = await probeVideo(downloadedPath);
          const storedFilename = path.basename(downloadedPath);
          updateProject(id, (p) => ({
            ...p,
            originalFilename: storedFilename,
            hasLocalVideoFile: true,
            videoUrl: `/api/media/uploads/${storedFilename}`,
            probe,
            stage: 'preprocessing',
            stageMessage: 'Video berhasil diambil. Memulai ulang pipeline AI...',
            progressPercent: 15,
          }));
          await runFullAiPipeline(id, downloadedPath);
        } catch (err) {
          updateProject(id, (p) => ({
            ...p,
            stage: 'error',
            stageMessage: 'Pengambilan ulang URL YouTube gagal.',
            errorMessage: err instanceof Error ? err.message : 'Gagal mengambil video dari URL.',
          }));
          if (downloadedPath && fs.existsSync(downloadedPath)) fs.rmSync(downloadedPath, { force: true });
        } finally {
          activePipelines.delete(id);
        }
      })();
      res.json({ project: startedProject, started: true });
      return;
    }

    const storedFilename = path.basename(project.videoUrl);
    const videoFilePath = safeResolve(DIRS.uploads, storedFilename);
    if (!fs.existsSync(videoFilePath)) {
      res.status(404).json({ error: 'Berkas video sumber tidak ditemukan di penyimpanan.' });
      return;
    }

    activePipelines.add(id);
    const startedProject = updateProject(id, (p) => ({
      ...p,
      stage: 'preprocessing',
      stageMessage: 'Memulai pipeline AI AWX CLIP...',
      progressPercent: 10,
      errorMessage: undefined,
    }));

    // Run real pipeline asynchronously while client polls real progress
    runFullAiPipeline(id, videoFilePath)
      .catch((err) => {
        console.error(`Pipeline error for ${id}:`, err);
      })
      .finally(() => {
        activePipelines.delete(id);
      });

    res.json({ project: startedProject, started: true });
  } catch (err) {
    res.status(400).json({ error: (err as Error).message });
  }
});

// Attach a local original video file to an existing youtube_direct project to enable physical 1080p MP4 export
app.post(
  '/api/projects/:id/attach-video',
  uploadSingle.single('video'),
  async (req: Request, res: Response) => {
    try {
      const id = sanitizeId(String(req.params.id));
      const project = getProject(id);
      if (!project) {
        if (req.file) fs.rmSync(req.file.path, { force: true });
        res.status(404).json({ error: 'Proyek tidak ditemukan.' });
        return;
      }
      if (!req.file) {
        res.status(400).json({ error: 'Berkas video tidak ditemukan.' });
        return;
      }

      const ext = normalizeExt(req.file.originalname, req.file.mimetype);
      const storedFilename = `${id}${ext}`;
      const finalVideoPath = safeResolve(DIRS.uploads, storedFilename);
      fs.renameSync(req.file.path, finalVideoPath);

      const probe = await probeVideo(finalVideoPath);
      const targetAspect = project.preferredAspectRatio ?? '9:16';
      const targetRes = clampExportResolution(project.preferredResolution ?? 1080);

      const updatedClips: GeneratedClip[] = [];
      for (const clip of project.clips) {
        const previewFilename = `${id}_${clip.id}.mp4`;
        const previewPath = safeResolve(DIRS.clips, previewFilename);
        const safeStart = Math.max(0, Math.min(probe.duration - 2, clip.startTime));
        const safeEnd = Math.max(safeStart + 2, Math.min(probe.duration, clip.endTime));
        const clipDuration = Math.round((safeEnd - safeStart) * 100) / 100;
        await cutPreviewClip(
          finalVideoPath,
          previewPath,
          safeStart,
          safeEnd,
          probe.hasAudio,
        );

        const preparedClip: GeneratedClip = {
          ...clip,
          startTime: safeStart,
          endTime: safeEnd,
          duration: clipDuration,
          previewUrl: `/api/media/clips/${previewFilename}`,
        };

        // Immediately render ready-to-download TikTok/IG MP4 for every clip
        const exp = await renderClipToVerifiedMp4({
          projectId: id,
          sourceVideoPath: finalVideoPath,
          srcProbe: probe,
          clip: preparedClip,
          aspectRatio: targetAspect,
          targetResolution: targetRes,
          subtitleStyle: clip.subtitleStyle ?? project.preferredSubtitleStyle ?? 'viral_highlight',
          burnSubtitles: true,
        });

        updatedClips.push({
          ...preparedClip,
          exports: [exp, ...clip.exports],
        });
      }

      const updated = updateProject(id, (p) => ({
        ...p,
        originalFilename: req.file?.originalname || p.originalFilename,
        hasLocalVideoFile: true,
        videoUrl: `/api/media/uploads/${storedFilename}`,
        probe,
        stageMessage: `${updatedClips.length} klip siap diunduh & diunggah ke TikTok / Instagram Reels.`,
        clips: updatedClips,
      }));

      res.json({ project: updated });
    } catch (err) {
      if (req.file && fs.existsSync(req.file.path)) {
        fs.rmSync(req.file.path, { force: true });
      }
      res.status(400).json({
        error:
          err instanceof Error
            ? err.message
            : 'Gagal melampirkan berkas video asli.',
      });
    }
  },
);

// 4. Manual Indonesian Subtitle Correction API
app.patch(
  '/api/projects/:id/clips/:clipId/subtitles',
  (req: Request, res: Response) => {
    try {
      const id = sanitizeId(String(req.params.id));
      const clipId = sanitizeId(String(req.params.clipId));
      const subtitles = req.body?.subtitles as SubtitleSegment[] | undefined;

      if (!Array.isArray(subtitles)) {
        res.status(400).json({ error: 'Daftar subtitle tidak valid.' });
        return;
      }

      const cleaned: SubtitleSegment[] = subtitles
        .map((s, idx) => ({
          id: typeof s.id === 'string' && s.id ? s.id : `${clipId}_sub_${idx + 1}`,
          startTime: Math.max(0, Number(s.startTime) || 0),
          endTime: Math.max(0.2, Number(s.endTime) || 0.5),
          text: String(s.text ?? '').trim(),
          speaker: s.speaker ? String(s.speaker).trim() : undefined,
        }))
        .filter((s) => s.text.length > 0 && s.endTime > s.startTime)
        .sort((a, b) => a.startTime - b.startTime);

      const updated = updateProject(id, (prev) => ({
        ...prev,
        clips: prev.clips.map((c) =>
          c.id === clipId ? { ...c, subtitles: cleaned } : c,
        ),
      }));

      res.json({ project: updated });
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
    }
  },
);

// 5. Reframing Mode Update API
app.patch(
  '/api/projects/:id/clips/:clipId/reframe',
  (req: Request, res: Response) => {
    try {
      const id = sanitizeId(String(req.params.id));
      const clipId = sanitizeId(String(req.params.clipId));
      const mode = req.body?.reframeMode as ReframeMode;
      const allowedModes: ReframeMode[] = [
        'ai_tracking',
        'center',
        'left',
        'right',
        'original_16_9',
      ];
      if (!allowedModes.includes(mode)) {
        res.status(400).json({ error: 'Mode reframing tidak valid.' });
        return;
      }

      const updated = updateProject(id, (prev) => ({
        ...prev,
        clips: prev.clips.map((c) =>
          c.id === clipId ? { ...c, reframeMode: mode } : c,
        ),
      }));

      res.json({ project: updated });
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
    }
  },
);

// 5b. Subtitle Style Update API
app.patch(
  '/api/projects/:id/clips/:clipId/subtitle-style',
  (req: Request, res: Response) => {
    try {
      const id = sanitizeId(String(req.params.id));
      const clipId = sanitizeId(String(req.params.clipId));
      const style = sanitizeSubtitleStyle(req.body?.subtitleStyle);

      const updated = updateProject(id, (prev) => ({
        ...prev,
        clips: prev.clips.map((c) =>
          c.id === clipId ? { ...c, subtitleStyle: style } : c,
        ),
      }));

      res.json({ project: updated });
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
    }
  },
);

// 6. Real H.264 MP4 Export API (clamped 700px - 1080px)
app.post(
  '/api/projects/:id/clips/:clipId/export',
  async (req: Request, res: Response) => {
    try {
      const id = sanitizeId(String(req.params.id));
      const clipId = sanitizeId(String(req.params.clipId));
      const burnSubtitles = req.body?.burnSubtitles !== false;
      const aspectRatio = sanitizeAspectRatio(req.body?.aspectRatio);

      const project = getProject(id);
      if (!project) {
        res.status(404).json({ error: 'Proyek tidak ditemukan.' });
        return;
      }

      const clip = project.clips.find((c) => c.id === clipId);
      if (!clip) {
        res.status(404).json({ error: 'Klip tidak ditemukan.' });
        return;
      }

      if (project.sourceType === 'youtube_direct' && !project.hasLocalVideoFile) {
        res.status(400).json({
          error:
            'Render berkas MP4 membutuhkan file video asli. Lampirkan berkas video Anda pada tab Ekspor untuk merender klip dengan subtitle dan Auto Reframing ini.',
        });
        return;
      }

      const sourceVideoPath = safeResolve(
        DIRS.uploads,
        path.basename(project.videoUrl),
      );
      if (!fs.existsSync(sourceVideoPath)) {
        res.status(404).json({ error: 'Video sumber tidak ditemukan.' });
        return;
      }

      const requestedRes =
        req.body?.targetResolution !== undefined
          ? Number(req.body.targetResolution)
          : project.preferredResolution ?? 1080;
      const subtitleStyle = sanitizeSubtitleStyle(
        req.body?.subtitleStyle ??
          clip.subtitleStyle ??
          project.preferredSubtitleStyle,
      );

      const exportRecord = await renderClipToVerifiedMp4({
        projectId: id,
        sourceVideoPath,
        srcProbe: project.probe,
        clip,
        aspectRatio,
        targetResolution: requestedRes,
        subtitleStyle,
        burnSubtitles,
      });

      const updated = updateProject(id, (prev) => ({
        ...prev,
        clips: prev.clips.map((c) =>
          c.id === clipId ? { ...c, exports: [exportRecord, ...c.exports] } : c,
        ),
      }));

      res.json({ project: updated, exportResult: exportRecord });
    } catch (err) {
      res.status(500).json({
        error:
          err instanceof Error
            ? err.message
            : 'Gagal mengekspor video MP4.',
      });
    }
  },
);

// 6b. Batch Export ALL Clips Ready for TikTok & Instagram Reels
app.post('/api/projects/:id/export-all', async (req: Request, res: Response) => {
  try {
    const id = sanitizeId(String(req.params.id));
    const burnSubtitles = req.body?.burnSubtitles !== false;
    const aspectRatio = sanitizeAspectRatio(req.body?.aspectRatio);
    const project = getProject(id);
    if (!project) {
      res.status(404).json({ error: 'Proyek tidak ditemukan.' });
      return;
    }

    if (project.sourceType === 'youtube_direct' && !project.hasLocalVideoFile) {
      res.status(400).json({
        error:
          'Render berkas MP4 membutuhkan file video asli. Lampirkan berkas video Anda untuk merender semua klip sekaligus.',
      });
      return;
    }

    const sourceVideoPath = safeResolve(
      DIRS.uploads,
      path.basename(project.videoUrl),
    );
    if (!fs.existsSync(sourceVideoPath)) {
      res.status(404).json({ error: 'Video sumber tidak ditemukan.' });
      return;
    }

    const requestedRes =
      req.body?.targetResolution !== undefined
        ? Number(req.body.targetResolution)
        : project.preferredResolution ?? 1080;
    const overrideStyle = req.body?.subtitleStyle
      ? sanitizeSubtitleStyle(req.body.subtitleStyle)
      : undefined;

    const updatedClips: GeneratedClip[] = [];
    for (const clip of project.clips) {
      const styleToUse =
        overrideStyle ??
        clip.subtitleStyle ??
        project.preferredSubtitleStyle ??
        'viral_highlight';
      const exportRecord = await renderClipToVerifiedMp4({
        projectId: id,
        sourceVideoPath,
        srcProbe: project.probe,
        clip,
        aspectRatio,
        targetResolution: requestedRes,
        subtitleStyle: styleToUse,
        burnSubtitles,
      });
      updatedClips.push({
        ...clip,
        subtitleStyle: styleToUse,
        exports: [exportRecord, ...clip.exports],
      });
    }

    const updated = updateProject(id, (prev) => ({
      ...prev,
      clips: updatedClips,
    }));

    res.json({ project: updated });
  } catch (err) {
    res.status(500).json({
      error:
        err instanceof Error
          ? err.message
          : 'Gagal mengekspor seluruh klip MP4.',
    });
  }
});

// 6c. Download SRT Subtitles for any clip
function formatSrtTime(sec: number): string {
  const safe = Math.max(0, sec);
  const hours = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = Math.floor(safe % 60);
  const ms = Math.floor((safe - Math.floor(safe)) * 1000);
  return `${String(hours).padStart(2, '0')}:${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')},${String(ms).padStart(3, '0')}`;
}

app.get(
  '/api/projects/:id/clips/:clipId/subtitles.srt',
  (req: Request, res: Response) => {
    try {
      const id = sanitizeId(String(req.params.id));
      const clipId = sanitizeId(String(req.params.clipId));
      const project = getProject(id);
      if (!project) {
        res.status(404).send('Proyek tidak ditemukan.');
        return;
      }
      const clip = project.clips.find((c) => c.id === clipId);
      if (!clip) {
        res.status(404).send('Klip tidak ditemukan.');
        return;
      }
      const srtBody = clip.subtitles
        .map(
          (s, idx) =>
            `${idx + 1}\n${formatSrtTime(s.startTime)} --> ${formatSrtTime(s.endTime)}\n${s.text.trim()}\n`,
        )
        .join('\n');
      res.setHeader('Content-Type', 'application/x-subrip; charset=utf-8');
      res.setHeader(
        'Content-Disposition',
        `attachment; filename="AWX_CLIP_${clipId}.srt"`,
      );
      res.send(srtBody);
    } catch {
      res.status(400).send('Permintaan subtitle tidak valid.');
    }
  },
);

// 7. Secure Media Streaming (HTTP Range Requests) & Download
function serveMediaFile(baseDir: string, contentTypeFallback: string) {
  return (req: Request, res: Response) => {
    try {
      const filename = path.basename(String(req.params.filename ?? ''));
      if (!/^[a-zA-Z0-9._-]+$/.test(filename)) {
        res.status(400).send('Nama berkas tidak valid.');
        return;
      }
      const filePath = safeResolve(baseDir, filename);
      if (!fs.existsSync(filePath)) {
        res.status(404).send('Berkas tidak ditemukan.');
        return;
      }

      const stat = fs.statSync(filePath);
      const ext = path.extname(filename).toLowerCase();
      const mimeMap: Record<string, string> = {
        '.mp4': 'video/mp4',
        '.mov': 'video/quicktime',
        '.webm': 'video/webm',
        '.mkv': 'video/x-matroska',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
      };
      const contentType = mimeMap[ext] ?? contentTypeFallback;

      if (req.query.download === '1') {
        res.setHeader(
          'Content-Disposition',
          `attachment; filename="AWX_CLIP_${filename}"`,
        );
      }

      const range = req.headers.range;
      if (range && contentType.startsWith('video/')) {
        const parts = range.replace(/bytes=/, '').split('-');
        const start = parseInt(parts[0], 10);
        const end = parts[1] ? parseInt(parts[1], 10) : stat.size - 1;
        if (Number.isNaN(start) || start >= stat.size || end >= stat.size) {
          res.status(416).setHeader('Content-Range', `bytes */${stat.size}`).end();
          return;
        }
        const chunkSize = end - start + 1;
        res.writeHead(206, {
          'Content-Range': `bytes ${start}-${end}/${stat.size}`,
          'Accept-Ranges': 'bytes',
          'Content-Length': chunkSize,
          'Content-Type': contentType,
        });
        fs.createReadStream(filePath, { start, end }).pipe(res);
      } else {
        res.writeHead(200, {
          'Content-Length': stat.size,
          'Content-Type': contentType,
          'Accept-Ranges': 'bytes',
        });
        fs.createReadStream(filePath).pipe(res);
      }
    } catch {
      res.status(403).send('Akses ditolak.');
    }
  };
}

app.get('/api/media/uploads/:filename', serveMediaFile(DIRS.uploads, 'video/mp4'));
app.get('/api/media/clips/:filename', serveMediaFile(DIRS.clips, 'video/mp4'));
app.get('/api/media/exports/:filename', serveMediaFile(DIRS.exports, 'video/mp4'));
app.get('/api/media/thumbs/:filename', serveMediaFile(DIRS.thumbs, 'image/jpeg'));

// 8. Real-World Mandatory Testing Report API
app.get('/api/testing-report', (_req: Request, res: Response) => {
  res.json({ report: getTestingReport() });
});

app.post('/api/testing-report/run', async (_req: Request, res: Response) => {
  try {
    const report = await runMandatoryRealWorldTests();
    res.json({ report });
  } catch (err) {
    res.status(500).json({
      error:
        err instanceof Error
          ? err.message
          : 'Gagal menjalankan uji pipeline nyata.',
    });
  }
});

// Start Vite dev middleware or static production build on port 3000
async function startServer() {
  const PORT = 3000;
  const isProd = process.env.NODE_ENV === 'production';

  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`AWX CLIP server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start AWX CLIP server:', err);
  process.exit(1);
});
