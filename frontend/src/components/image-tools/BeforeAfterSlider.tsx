import { useRef, useState } from 'react';
import { Box, Chip, IconButton, Paper, Stack, Tooltip, Typography } from '@mui/material';
import ZoomInIcon from '@mui/icons-material/ZoomIn';
import ZoomOutIcon from '@mui/icons-material/ZoomOut';
import RestartAltIcon from '@mui/icons-material/RestartAlt';
import CompareIcon from '@mui/icons-material/Compare';

interface BeforeAfterSliderProps {
  beforeUrl: string;
  afterUrl: string | null;
  fullResAfterUrl?: string | null;
  beforeLabel?: string;
  afterLabel?: string;
  skyReplacedNote?: string | null;
  onCompare100Change?: (active: boolean) => void;
}

export function BeforeAfterSlider({
  beforeUrl,
  afterUrl,
  fullResAfterUrl,
  beforeLabel = 'Original',
  afterLabel = 'Preview',
  skyReplacedNote,
  onCompare100Change,
}: BeforeAfterSliderProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [splitPct, setSplitPct] = useState(50);
  const [zoom, setZoom] = useState(1);
  const [compare100, setCompare100] = useState(false);
  const [naturalSize, setNaturalSize] = useState<{ w: number; h: number } | null>(null);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const panningRef = useRef<{ startX: number; startY: number; origX: number; origY: number } | null>(null);

  const toggleCompare100 = () => {
    if (compare100) {
      setCompare100(false);
      onCompare100Change?.(false);
      setZoom(1);
      setPan({ x: 0, y: 0 });
      return;
    }
    const el = containerRef.current;
    let targetZoom = 2;
    if (el && naturalSize && naturalSize.w > 0 && naturalSize.h > 0) {
      const cw = Math.max(1, el.clientWidth);
      const ch = Math.max(1, el.clientHeight);
      const fitScale = Math.min(cw / naturalSize.w, ch / naturalSize.h);
      targetZoom = Math.max(1, Math.min(8, Number((1 / Math.max(0.05, fitScale)).toFixed(2))));
    }
    setCompare100(true);
    onCompare100Change?.(true);
    setZoom(targetZoom);
    setPan({ x: 0, y: 0 });
  };

  const effectiveAfterUrl = (compare100 || zoom > 1.01) && fullResAfterUrl ? fullResAfterUrl : afterUrl;

  const updateSplitFromClientX = (clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pct = ((clientX - rect.left) / Math.max(1, rect.width)) * 100;
    setSplitPct(Math.max(0, Math.min(100, Number(pct.toFixed(1)))));
  };

  return (
    <Stack spacing={1} sx={{ width: '100%', height: '100%', alignItems: 'center' }}>
      <Paper
        elevation={1}
        sx={{
          px: 1.25,
          py: 0.25,
          borderRadius: 999,
          display: 'flex',
          alignItems: 'center',
          gap: 0.5,
          border: 1,
          borderColor: 'divider',
        }}
      >
        <CompareIcon fontSize="small" color="primary" />
        <Typography variant="caption" fontWeight={600}>
          {beforeLabel} / {afterLabel} ({Math.round(splitPct)}%)
        </Typography>
        <Tooltip title="Zoom out">
          <IconButton
            size="small"
            aria-label="Zoom out comparison"
            onClick={() => {
              setCompare100(false);
              setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))));
            }}
            sx={{ minWidth: 36, minHeight: 36 }}
          >
            <ZoomOutIcon fontSize="small" />
          </IconButton>
        </Tooltip>
        <Typography variant="caption" sx={{ minWidth: 40, textAlign: 'center' }}>
          {Math.round(zoom * 100)}%
        </Typography>
        <Tooltip title="Zoom in">
          <IconButton
            size="small"
            aria-label="Zoom in comparison"
            onClick={() => {
              setCompare100(false);
              setZoom((z) => Math.min(8, Number((z + 0.25).toFixed(2))));
            }}
            sx={{ minWidth: 36, minHeight: 36 }}
          >
            <ZoomInIcon fontSize="small" />
          </IconButton>
        </Tooltip>
        <Chip
          size="small"
          label="Compare at 100%"
          color={compare100 ? 'primary' : 'default'}
          variant={compare100 ? 'filled' : 'outlined'}
          clickable
          data-testid="compare-100-toggle"
          onClick={toggleCompare100}
          sx={{ height: 26, fontSize: '0.7rem' }}
        />
        <Tooltip title="Reset view">
          <IconButton
            size="small"
            aria-label="Reset comparison zoom and pan"
            onClick={() => {
              setCompare100(false);
              setZoom(1);
              setPan({ x: 0, y: 0 });
              setSplitPct(50);
            }}
            sx={{ minWidth: 36, minHeight: 36 }}
          >
            <RestartAltIcon fontSize="small" />
          </IconButton>
        </Tooltip>
      </Paper>

      <Box
        ref={containerRef}
        data-testid="before-after-slider"
        onPointerDown={(e) => {
          if (zoom > 1) {
            panningRef.current = {
              startX: e.clientX,
              startY: e.clientY,
              origX: pan.x,
              origY: pan.y,
            };
            const onMove = (ev: PointerEvent) => {
              if (!panningRef.current) return;
              setPan({
                x: panningRef.current.origX + (ev.clientX - panningRef.current.startX),
                y: panningRef.current.origY + (ev.clientY - panningRef.current.startY),
              });
            };
            const onUp = () => {
              panningRef.current = null;
              window.removeEventListener('pointermove', onMove);
              window.removeEventListener('pointerup', onUp);
            };
            window.addEventListener('pointermove', onMove);
            window.addEventListener('pointerup', onUp);
          }
        }}
        sx={{
          position: 'relative',
          width: '100%',
          maxWidth: 760,
          flex: 1,
          minHeight: { xs: 240, sm: 360 },
          maxHeight: { xs: 360, sm: 540 },
          borderRadius: 2,
          overflow: 'hidden',
          border: 1,
          borderColor: 'divider',
          bgcolor: 'background.paper',
          backgroundImage:
            'repeating-conic-gradient(rgba(148,163,184,0.12) 0% 25%, transparent 0% 50%)',
          backgroundSize: '20px 20px',
          cursor: zoom > 1 ? 'grab' : 'default',
          userSelect: 'none',
          touchAction: 'none',
        }}
      >
        {/* Before Layer */}
        <Box
          component="img"
          src={beforeUrl}
          alt={beforeLabel}
          draggable={false}
          onLoad={(e) => {
            const imgEl = e.currentTarget;
            if (imgEl.naturalWidth > 0 && imgEl.naturalHeight > 0) {
              setNaturalSize({ w: imgEl.naturalWidth, h: imgEl.naturalHeight });
            }
          }}
          sx={{
            position: 'absolute',
            inset: 0,
            width: '100%',
            height: '100%',
            objectFit: 'contain',
            transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
            transformOrigin: 'center center',
            transition: 'transform 150ms ease',
            imageRendering: 'auto',
            pointerEvents: 'none',
          }}
        />

        {/* After Layer clipped smoothly */}
        {effectiveAfterUrl && (
          <Box
            component="img"
            src={effectiveAfterUrl}
            alt={afterLabel}
            draggable={false}
            sx={{
              position: 'absolute',
              inset: 0,
              width: '100%',
              height: '100%',
              objectFit: 'contain',
              clipPath: `inset(0 0 0 ${splitPct}%)`,
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
              transformOrigin: 'center center',
              transition: 'transform 150ms ease',
              imageRendering: 'auto',
              pointerEvents: 'none',
            }}
          />
        )}

        {/* Badges */}
        <Box
          sx={{
            position: 'absolute',
            top: 8,
            left: 8,
            px: 1,
            py: 0.25,
            borderRadius: 1,
            bgcolor: 'rgba(15, 23, 42, 0.72)',
            color: '#fff',
            fontSize: '0.72rem',
            fontWeight: 600,
            pointerEvents: 'none',
          }}
        >
          {beforeLabel}
        </Box>
        {afterUrl && (
          <Box
            sx={{
              position: 'absolute',
              top: 8,
              right: 8,
              px: 1,
              py: 0.25,
              borderRadius: 1,
              bgcolor: 'rgba(29, 78, 216, 0.85)',
              color: '#fff',
              fontSize: '0.72rem',
              fontWeight: 600,
              pointerEvents: 'none',
            }}
          >
            {afterLabel}
          </Box>
        )}
        {skyReplacedNote && (
          <Box
            data-testid="sky-replaced-banner"
            sx={{
              position: 'absolute',
              bottom: 8,
              left: '50%',
              transform: 'translateX(-50%)',
              px: 1.25,
              py: 0.35,
              borderRadius: 1,
              bgcolor: 'rgba(180, 83, 9, 0.9)',
              color: '#fff',
              fontSize: '0.72rem',
              fontWeight: 700,
              pointerEvents: 'none',
              whiteSpace: 'nowrap',
            }}
          >
            {skyReplacedNote}
          </Box>
        )}

        {/* Split handle */}
        {afterUrl && (
          <Box
            role="slider"
            tabIndex={0}
            aria-label="Before and after split slider"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(splitPct)}
            data-testid="before-after-handle"
            onKeyDown={(e) => {
              if (e.key === 'ArrowLeft') setSplitPct((p) => Math.max(0, p - 4));
              if (e.key === 'ArrowRight') setSplitPct((p) => Math.min(100, p + 4));
            }}
            onPointerDown={(e) => {
              e.stopPropagation();
              updateSplitFromClientX(e.clientX);
              const onMove = (ev: PointerEvent) => updateSplitFromClientX(ev.clientX);
              const onUp = () => {
                window.removeEventListener('pointermove', onMove);
                window.removeEventListener('pointerup', onUp);
              };
              window.addEventListener('pointermove', onMove);
              window.addEventListener('pointerup', onUp);
            }}
            sx={{
              position: 'absolute',
              top: 0,
              bottom: 0,
              left: `${splitPct}%`,
              transform: 'translateX(-50%)',
              width: 32,
              cursor: 'ew-resize',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              touchAction: 'none',
            }}
          >
            <Box sx={{ position: 'absolute', top: 0, bottom: 0, width: 2, bgcolor: '#fff', boxShadow: 2 }} />
            <Box
              sx={{
                position: 'relative',
                width: 28,
                height: 28,
                borderRadius: '50%',
                bgcolor: 'primary.main',
                color: '#fff',
                border: '2px solid #fff',
                boxShadow: 3,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                fontSize: '0.7rem',
                fontWeight: 700,
              }}
            >
              ↔
            </Box>
          </Box>
        )}
      </Box>
    </Stack>
  );
}
