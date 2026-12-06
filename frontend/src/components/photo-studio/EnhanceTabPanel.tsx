import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Alert,
  Box,
  Button,
  Chip,
  FormControl,
  FormControlLabel,
  InputLabel,
  MenuItem,
  Paper,
  Select,
  Slider,
  Stack,
  Switch,
  TextField,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from '@mui/material';
import AutoFixHighOutlinedIcon from '@mui/icons-material/AutoFixHighOutlined';
import AutoAwesomeOutlinedIcon from '@mui/icons-material/AutoAwesomeOutlined';
import CameraAltOutlinedIcon from '@mui/icons-material/CameraAltOutlined';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';
import ZoomOutMapOutlinedIcon from '@mui/icons-material/ZoomOutMapOutlined';
import RestartAltIcon from '@mui/icons-material/RestartAlt';
import Checkbox from '@mui/material/Checkbox';
import type {
  AutoEnhanceSourceQuality,
  DslrBackgroundMode,
  DslrDetailPreset,
  DslrGradePreset,
  DslrPreset,
  PhotoStudioAutoEnhanceState,
  PhotoStudioDslrLookState,
  PhotoStudioEnhanceState,
  PhotoStudioSkyReplaceState,
  SkyReplacePreset,
} from '../../types';

export const DSLR_PRESET_DEFAULTS: Record<DslrPreset, PhotoStudioDslrLookState> = {
  natural: {
    preset: 'natural',
    strength: 1.0,
    enable_wb_exposure: true,
    wb_strength: 0.45,
    exposure_strength: 0.4,
    enable_local_tone: true,
    local_tone_strength: 0.35,
    background_mode: 'sharp',
    bokeh_radius: 12,
    bokeh_feather: 8,
    focus_x: 0.5,
    focus_y: 0.4,
    enable_clarity: true,
    clarity_strength: 0.3,
    enable_denoise: true,
    denoise_strength: 0.25,
    enable_sharpen: true,
    sharpen_strength: 0.35,
    enable_upscale: false,
    grain_match: 0.35,
    enable_grade_vignette: false,
    grade_preset: 'natural',
    grade_opacity: 0.35,
    vignette_strength: 0.25,
    detail_enhance_enabled: false,
    detail_preset: 'natural',
    detail_strength: 0.3,
    show_texture_heatmap: false,
    enable_dehaze: false,
    dehaze_strength: 0,
    nature_vivid_enabled: false,
    nature_vivid_strength: 0.4,
    protect_skin_tones: true,
  },
  portrait: {
    preset: 'portrait',
    strength: 1.0,
    enable_wb_exposure: true,
    wb_strength: 0.5,
    exposure_strength: 0.45,
    enable_local_tone: true,
    local_tone_strength: 0.3,
    background_mode: 'portrait_blur',
    bokeh_radius: 24,
    bokeh_feather: 10,
    focus_x: 0.5,
    focus_y: 0.4,
    enable_clarity: true,
    clarity_strength: 0.45,
    enable_denoise: true,
    denoise_strength: 0.3,
    enable_sharpen: true,
    sharpen_strength: 0.4,
    enable_upscale: false,
    grain_match: 0.35,
    enable_grade_vignette: false,
    grade_preset: 'natural',
    grade_opacity: 0.35,
    vignette_strength: 0.25,
    detail_enhance_enabled: false,
    detail_preset: 'natural',
    detail_strength: 0.3,
    show_texture_heatmap: false,
    enable_dehaze: false,
    dehaze_strength: 0,
    nature_vivid_enabled: false,
    nature_vivid_strength: 0.4,
    protect_skin_tones: true,
  },
  landscape: {
    preset: 'landscape',
    strength: 1.0,
    enable_wb_exposure: true,
    wb_strength: 0.55,
    exposure_strength: 0.5,
    enable_local_tone: true,
    local_tone_strength: 0.65,
    background_mode: 'sharp',
    bokeh_radius: 0,
    bokeh_feather: 8,
    focus_x: 0.5,
    focus_y: 0.4,
    enable_clarity: true,
    clarity_strength: 0.5,
    enable_denoise: true,
    denoise_strength: 0.2,
    enable_sharpen: true,
    sharpen_strength: 0.45,
    enable_upscale: false,
    grain_match: 0.35,
    enable_grade_vignette: false,
    grade_preset: 'natural',
    grade_opacity: 0.35,
    vignette_strength: 0.25,
    detail_enhance_enabled: false,
    detail_preset: 'natural',
    detail_strength: 0.3,
    show_texture_heatmap: false,
    enable_dehaze: false,
    dehaze_strength: 0,
    nature_vivid_enabled: false,
    nature_vivid_strength: 0.4,
    protect_skin_tones: true,
  },
};

export const DEFAULT_SKY_REPLACE_STATE: PhotoStudioSkyReplaceState = {
  sky_preset: 'clear_blue',
  sky_image_b64: null,
  blend_strength: 0.92,
  confirmed: false,
};

export const DEFAULT_DSLR_LOOK_STATE: PhotoStudioDslrLookState = DSLR_PRESET_DEFAULTS.natural;

export const DEFAULT_AUTO_ENHANCE_STATE: PhotoStudioAutoEnhanceState = {
  enable_denoise: true,
  source_quality: 'auto',
  enable_face_restore: true,
  enable_upscale: false,
  enable_tone: true,
  enable_sharpen: true,
  upscale_scale: 2,
  restore_method: 'codeformer',
  fidelity: 0.7,
};

export const DEFAULT_ENHANCE_STATE: PhotoStudioEnhanceState = {
  denoise: 0,
  deblur: 0,
  low_light: 0,
  dehaze: 0,
  auto_tone: false,
  white_balance: 0,
  exposure: 0,
  shadows: 0,
  highlights: 0,
  vibrance: 0,
  upscale_scale: 1,
  tile_size: 256,
  max_longest_side: 8000,
  grain_match: 0,
};

interface EnhanceTabPanelProps {
  value: PhotoStudioEnhanceState;
  onChange: (next: PhotoStudioEnhanceState) => void;
  autoEnhanceEnabled: boolean;
  onToggleAutoEnhance: (enabled: boolean) => void;
  autoEnhanceState: PhotoStudioAutoEnhanceState;
  onChangeAutoEnhanceState: (next: PhotoStudioAutoEnhanceState) => void;
  dslrEnabled: boolean;
  onToggleDslr: (enabled: boolean) => void;
  dslrState: PhotoStudioDslrLookState;
  onChangeDslrState: (next: PhotoStudioDslrLookState) => void;
  dslrEffectivePreset: DslrPreset | null;
  skyNotice?: string | null;
  skyReplaceActive: boolean;
  onToggleSkyReplace: (active: boolean) => void;
  skyReplaceState: PhotoStudioSkyReplaceState;
  onChangeSkyReplaceState: (next: PhotoStudioSkyReplaceState) => void;
  estimate: { estimated_seconds: number; device_label: string } | null;
  onReset: () => void;
}

export function EnhanceTabPanel({
  value,
  onChange,
  autoEnhanceEnabled,
  onToggleAutoEnhance,
  autoEnhanceState,
  onChangeAutoEnhanceState,
  dslrEnabled,
  onToggleDslr,
  dslrState,
  onChangeDslrState,
  dslrEffectivePreset,
  skyNotice,
  skyReplaceActive,
  onToggleSkyReplace,
  skyReplaceState,
  onChangeSkyReplaceState,
  estimate,
  onReset,
}: EnhanceTabPanelProps) {
  const update = (patch: Partial<PhotoStudioEnhanceState>) => onChange({ ...value, ...patch });
  const updateAe = (patch: Partial<PhotoStudioAutoEnhanceState>) =>
    onChangeAutoEnhanceState({ ...autoEnhanceState, ...patch });
  const updateDslr = (patch: Partial<PhotoStudioDslrLookState>) =>
    onChangeDslrState({ ...dslrState, ...patch });
  const activePreset = dslrEffectivePreset ?? dslrState.preset;

  return (
    <Stack spacing={1.5} data-testid="photo-enhance-tab-panel">
      <Stack direction="row" justifyContent="space-between" alignItems="center">
        <Typography variant="subtitle2" fontWeight={700} sx={{ display: 'flex', alignItems: 'center', gap: 0.75 }}>
          <AutoFixHighOutlinedIcon fontSize="small" color="primary" />
          Whole Photo Enhance &amp; Upscale
        </Typography>
        <Button size="small" startIcon={<RestartAltIcon />} onClick={onReset} sx={{ minHeight: 34 }}>
          Reset
        </Button>
      </Stack>

      {/* DSLR Look Preset Chain */}
      <Paper
        variant="outlined"
        data-testid="dslr-look-panel"
        sx={{
          p: 1.25,
          borderRadius: 2,
          borderColor: dslrEnabled ? 'primary.main' : 'divider',
        }}
      >
        <Stack spacing={1.25}>
          <Stack direction="row" justifyContent="space-between" alignItems="center">
            <Chip
              icon={<CameraAltOutlinedIcon />}
              label="Make it DSLR"
              color="primary"
              variant={dslrEnabled ? 'filled' : 'outlined'}
              clickable
              data-testid="dslr-enable-chip"
              onClick={() => onToggleDslr(!dslrEnabled)}
            />
            {dslrEnabled && (
              <Chip
                size="small"
                variant="outlined"
                color="secondary"
                data-testid="dslr-active-preset-chip"
                label={
                  activePreset === 'portrait'
                    ? 'Portrait DSLR'
                    : activePreset === 'landscape'
                      ? 'Landscape DSLR'
                      : 'Natural DSLR'
                }
              />
            )}
          </Stack>

          {dslrEnabled && (
            <>
              <Stack direction="row" spacing={0.75} flexWrap="wrap" useFlexGap>
                {([
                  { id: 'natural', label: 'Natural DSLR' },
                  { id: 'portrait', label: 'Portrait DSLR' },
                  { id: 'landscape', label: 'Landscape DSLR' },
                ] as const).map((p) => (
                  <Chip
                    key={p.id}
                    size="small"
                    label={p.label}
                    clickable
                    color={activePreset === p.id ? 'primary' : 'default'}
                    variant={activePreset === p.id ? 'filled' : 'outlined'}
                    data-testid={`dslr-preset-${p.id}`}
                    onClick={() =>
                      onChangeDslrState({
                        ...DSLR_PRESET_DEFAULTS[p.id],
                        strength: dslrState.strength,
                        detail_enhance_enabled: dslrState.detail_enhance_enabled,
                        detail_preset: dslrState.detail_preset,
                        detail_strength: dslrState.detail_strength,
                        show_texture_heatmap: dslrState.show_texture_heatmap,
                        nature_vivid_enabled: dslrState.nature_vivid_enabled,
                        nature_vivid_strength: dslrState.nature_vivid_strength,
                        protect_skin_tones: dslrState.protect_skin_tones,
                      })
                    }
                  />
                ))}
              </Stack>

              {dslrState.preset === 'portrait' && dslrEffectivePreset === 'landscape' && (
                <Alert severity="info" sx={{ py: 0.25, fontSize: '0.75rem' }} data-testid="dslr-auto-landscape-note">
                  No subject detected — switched to Landscape DSLR
                </Alert>
              )}

              <Box>
                <Typography variant="caption" fontWeight={600} display="block" sx={{ mb: 0.5 }}>
                  Background Mode
                </Typography>
                <ToggleButtonGroup
                  size="small"
                  fullWidth
                  exclusive
                  value={dslrState.background_mode}
                  onChange={(_, val: DslrBackgroundMode | null) => {
                    if (val) updateDslr({ background_mode: val });
                  }}
                  data-testid="dslr-background-mode-group"
                >
                  <ToggleButton value="sharp" data-testid="dslr-bg-sharp" sx={{ py: 0.4, fontSize: '0.72rem' }}>
                    Sharp
                  </ToggleButton>
                  <ToggleButton value="portrait_blur" data-testid="dslr-bg-portrait-blur" sx={{ py: 0.4, fontSize: '0.72rem' }}>
                    Portrait Blur
                  </ToggleButton>
                  <ToggleButton value="off" data-testid="dslr-bg-off" sx={{ py: 0.4, fontSize: '0.72rem' }}>
                    Off
                  </ToggleButton>
                </ToggleButtonGroup>
              </Box>

              <Box>
                <Typography variant="caption" fontWeight={600}>
                  DSLR Strength: {Math.round(dslrState.strength * 100)}%
                </Typography>
                <Slider
                  size="small"
                  min={0}
                  max={1}
                  step={0.05}
                  value={dslrState.strength}
                  onChange={(_, v) => updateDslr({ strength: v as number })}
                  data-testid="dslr-strength-slider"
                />
              </Box>

              <Box>
                <FormControlLabel
                  control={
                    <Switch
                      size="small"
                      checked={dslrState.enable_dehaze}
                      onChange={(e) =>
                        updateDslr({
                          enable_dehaze: e.target.checked,
                          dehaze_strength: e.target.checked && dslrState.dehaze_strength <= 0 ? 0.35 : dslrState.dehaze_strength,
                        })
                      }
                      data-testid="dslr-dehaze-switch"
                    />
                  }
                  label={<Typography variant="caption" fontWeight={600}>Haze / Overcast Fix (Before Color Grade)</Typography>}
                />
                {dslrState.enable_dehaze && (
                  <Box>
                    <Typography variant="caption">
                      Dehaze Strength: {Math.round(dslrState.dehaze_strength * 100)}%
                    </Typography>
                    <Slider
                      size="small"
                      min={0}
                      max={1}
                      step={0.05}
                      value={dslrState.dehaze_strength}
                      onChange={(_, v) => updateDslr({ dehaze_strength: v as number })}
                      data-testid="dslr-dehaze-slider"
                    />
                  </Box>
                )}
                {skyNotice && (
                  <Alert severity="info" sx={{ py: 0.25, fontSize: '0.75rem', mt: 0.5 }} data-testid="dslr-limited-sky-notice">
                    {skyNotice}
                  </Alert>
                )}
              </Box>

              <Accordion disableGutters variant="outlined" sx={{ borderRadius: 1.5, '&:before': { display: 'none' } }}>
                <AccordionSummary expandIcon={<ExpandMoreIcon />} data-testid="dslr-advanced-toggle">
                  <Typography variant="caption" fontWeight={700}>
                    Advanced (8 DSLR Steps)
                  </Typography>
                </AccordionSummary>
                <AccordionDetails sx={{ pt: 0 }}>
                  <Stack spacing={1}>
                    <Box>
                      <FormControlLabel
                        control={<Checkbox size="small" checked={dslrState.enable_wb_exposure} onChange={(e) => updateDslr({ enable_wb_exposure: e.target.checked })} />}
                        label={<Typography variant="caption">1. Auto WB &amp; Exposure (Skin-Safe)</Typography>}
                      />
                      {dslrState.enable_wb_exposure && (
                        <Slider size="small" min={0} max={1} step={0.05} value={dslrState.wb_strength} onChange={(_, v) => updateDslr({ wb_strength: v as number, exposure_strength: v as number })} />
                      )}
                    </Box>

                    <Box>
                      <FormControlLabel
                        control={<Checkbox size="small" checked={dslrState.enable_local_tone} onChange={(e) => updateDslr({ enable_local_tone: e.target.checked })} />}
                        label={<Typography variant="caption">2. Local Tone / HDR Detail: {Math.round(dslrState.local_tone_strength * 100)}%</Typography>}
                      />
                      {dslrState.enable_local_tone && (
                        <Slider size="small" min={0} max={1} step={0.05} value={dslrState.local_tone_strength} onChange={(_, v) => updateDslr({ local_tone_strength: v as number })} />
                      )}
                    </Box>

                    <Box>
                      <Typography variant="caption" fontWeight={600} display="block">
                        3. Background Mode: {dslrState.background_mode === 'portrait_blur' ? `Portrait Blur (${dslrState.bokeh_radius}px)` : dslrState.background_mode === 'sharp' ? 'Sharp' : 'Off'}
                      </Typography>
                      {dslrState.background_mode === 'portrait_blur' && (
                        <Stack spacing={0.5} sx={{ mt: 0.5 }}>
                          <Typography variant="caption">Aperture / Blur Radius: {dslrState.bokeh_radius}px</Typography>
                          <Slider size="small" min={0} max={45} step={1} value={dslrState.bokeh_radius} onChange={(_, v) => updateDslr({ bokeh_radius: v as number })} data-testid="dslr-bokeh-radius-slider" />
                          <Typography variant="caption">Edge Feather: {dslrState.bokeh_feather}px</Typography>
                          <Slider size="small" min={1} max={24} step={1} value={dslrState.bokeh_feather} onChange={(_, v) => updateDslr({ bokeh_feather: v as number })} />
                          <Typography variant="caption">Focus Point X: {Math.round(dslrState.focus_x * 100)}%</Typography>
                          <Slider size="small" min={0} max={1} step={0.05} value={dslrState.focus_x} onChange={(_, v) => updateDslr({ focus_x: v as number })} />
                          <Typography variant="caption">Focus Point Y: {Math.round(dslrState.focus_y * 100)}%</Typography>
                          <Slider size="small" min={0} max={1} step={0.05} value={dslrState.focus_y} onChange={(_, v) => updateDslr({ focus_y: v as number })} />
                        </Stack>
                      )}
                    </Box>

                    <Box>
                      <FormControlLabel
                        control={<Checkbox size="small" checked={dslrState.enable_clarity} onChange={(e) => updateDslr({ enable_clarity: e.target.checked })} />}
                        label={<Typography variant="caption">4. Skin-Safe Clarity: {Math.round(dslrState.clarity_strength * 100)}%</Typography>}
                      />
                      {dslrState.enable_clarity && (
                        <Slider size="small" min={0} max={1} step={0.05} value={dslrState.clarity_strength} onChange={(_, v) => updateDslr({ clarity_strength: v as number })} />
                      )}
                    </Box>

                    <Box>
                      <FormControlLabel
                        control={<Checkbox size="small" checked={dslrState.enable_denoise} onChange={(e) => updateDslr({ enable_denoise: e.target.checked })} />}
                        label={<Typography variant="caption">5. Pre-Sharpen Denoise: {Math.round(dslrState.denoise_strength * 100)}%</Typography>}
                      />
                      {dslrState.enable_denoise && (
                        <Slider size="small" min={0} max={1} step={0.05} value={dslrState.denoise_strength} onChange={(_, v) => updateDslr({ denoise_strength: v as number })} />
                      )}
                    </Box>

                    <Box>
                      <FormControlLabel
                        control={<Checkbox size="small" checked={dslrState.enable_sharpen} onChange={(e) => updateDslr({ enable_sharpen: e.target.checked })} />}
                        label={<Typography variant="caption">6. Natural Sharpening: {Math.round(dslrState.sharpen_strength * 100)}%</Typography>}
                      />
                      {dslrState.enable_sharpen && (
                        <Slider size="small" min={0} max={1} step={0.05} value={dslrState.sharpen_strength} onChange={(_, v) => updateDslr({ sharpen_strength: v as number })} />
                      )}
                    </Box>

                    <Box>
                      <FormControlLabel
                        control={<Checkbox size="small" checked={dslrState.enable_upscale} onChange={(e) => updateDslr({ enable_upscale: e.target.checked })} data-testid="dslr-step-upscale" />}
                        label={<Typography variant="caption">7. 2× Upscale + Grain Match ({Math.round(dslrState.grain_match * 100)}%)</Typography>}
                      />
                      {dslrState.enable_upscale && (
                        <Slider size="small" min={0} max={1} step={0.05} value={dslrState.grain_match} onChange={(_, v) => updateDslr({ grain_match: v as number })} />
                      )}
                    </Box>

                    <Box>
                      <FormControlLabel
                        control={<Checkbox size="small" checked={dslrState.enable_grade_vignette} onChange={(e) => updateDslr({ enable_grade_vignette: e.target.checked })} />}
                        label={<Typography variant="caption">8. Color Grade &amp; Vignette</Typography>}
                      />
                      {dslrState.enable_grade_vignette && (
                        <Stack spacing={0.75} sx={{ mt: 0.5 }}>
                          <FormControl size="small" fullWidth>
                            <InputLabel>Color Grade</InputLabel>
                            <Select
                              label="Color Grade"
                              value={dslrState.grade_preset}
                              onChange={(e) => updateDslr({ grade_preset: e.target.value as DslrGradePreset })}
                            >
                              <MenuItem value="natural">Natural</MenuItem>
                              <MenuItem value="warm">Warm</MenuItem>
                              <MenuItem value="cool">Cool</MenuItem>
                              <MenuItem value="studio">Studio</MenuItem>
                            </Select>
                          </FormControl>
                          <Typography variant="caption">Grade Opacity: {Math.round(dslrState.grade_opacity * 100)}%</Typography>
                          <Slider size="small" min={0} max={1} step={0.05} value={dslrState.grade_opacity} onChange={(_, v) => updateDslr({ grade_opacity: v as number })} />
                          <Typography variant="caption">Vignette: {Math.round(dslrState.vignette_strength * 100)}%</Typography>
                          <Slider size="small" min={0} max={1} step={0.05} value={dslrState.vignette_strength} onChange={(_, v) => updateDslr({ vignette_strength: v as number })} />
                        </Stack>
                      )}
                    </Box>
                  </Stack>
                </AccordionDetails>
              </Accordion>
            </>
          )}
        </Stack>
      </Paper>

      {/* Detail / Texture Enhance Mode ("Natural+") */}
      <Paper
        variant="outlined"
        data-testid="detail-texture-panel"
        sx={{
          p: 1.25,
          borderRadius: 2,
          borderColor: dslrState.detail_enhance_enabled ? 'primary.main' : 'divider',
        }}
      >
        <Stack spacing={1}>
          <FormControlLabel
            control={
              <Switch
                size="small"
                checked={dslrState.detail_enhance_enabled}
                onChange={(e) => updateDslr({ detail_enhance_enabled: e.target.checked })}
                data-testid="detail-enhance-switch"
              />
            }
            label={
              <Typography variant="subtitle2" fontWeight={700}>
                Detail / Texture Enhance (&quot;Natural+&quot;)
              </Typography>
            }
          />
          {(dslrState.detail_enhance_enabled || dslrState.nature_vivid_enabled) && (
            <>
              <Stack direction="row" spacing={0.75} flexWrap="wrap" useFlexGap>
                {([
                  { id: 'natural', label: 'Natural', strength: 0.3 },
                  { id: 'natural_plus', label: 'Natural+', strength: 0.55 },
                  { id: 'crisp', label: 'Crisp', strength: 0.85 },
                ] as const).map((p) => (
                  <Chip
                    key={p.id}
                    size="small"
                    label={p.label}
                    clickable
                    color={dslrState.detail_enhance_enabled && dslrState.detail_preset === p.id ? 'primary' : 'default'}
                    variant={dslrState.detail_enhance_enabled && dslrState.detail_preset === p.id ? 'filled' : 'outlined'}
                    data-testid={`detail-preset-${p.id}`}
                    onClick={() =>
                      updateDslr({
                        detail_enhance_enabled: true,
                        detail_preset: p.id as DslrDetailPreset,
                        detail_strength: p.strength,
                      })
                    }
                  />
                ))}
                <Chip
                  size="small"
                  label="Nature Vivid"
                  clickable
                  color={dslrState.nature_vivid_enabled ? 'success' : 'default'}
                  variant={dslrState.nature_vivid_enabled ? 'filled' : 'outlined'}
                  data-testid="nature-vivid-chip"
                  onClick={() => updateDslr({ nature_vivid_enabled: !dslrState.nature_vivid_enabled })}
                />
              </Stack>

              {dslrState.detail_enhance_enabled && (
                <>
                  <Box>
                    <Typography variant="caption" fontWeight={600}>
                      Texture Strength: {Math.round(dslrState.detail_strength * 100)}%
                    </Typography>
                    <Slider
                      size="small"
                      min={0}
                      max={1}
                      step={0.05}
                      value={dslrState.detail_strength}
                      onChange={(_, v) => updateDslr({ detail_strength: v as number })}
                      data-testid="detail-strength-slider"
                    />
                  </Box>

                  {(dslrState.detail_preset === 'crisp' || dslrState.detail_strength >= 0.75) && (
                    <Alert severity="warning" sx={{ py: 0.25, fontSize: '0.75rem' }} data-testid="detail-crisp-warning">
                      May look slightly processed at high strength
                    </Alert>
                  )}

                  <FormControlLabel
                    control={
                      <Switch
                        size="small"
                        checked={dslrState.show_texture_heatmap}
                        onChange={(e) => updateDslr({ show_texture_heatmap: e.target.checked })}
                        data-testid="detail-texture-heatmap-switch"
                      />
                    }
                    label={<Typography variant="caption">Texture Heatmap (Preview Only)</Typography>}
                  />
                </>
              )}

              {dslrState.nature_vivid_enabled && (
                <Stack spacing={0.75} sx={{ pt: 0.5, borderTop: '1px dashed', borderColor: 'divider' }} data-testid="nature-vivid-controls">
                  <Box>
                    <Typography variant="caption" fontWeight={600}>
                      Nature Vivid Strength: {Math.round(dslrState.nature_vivid_strength * 100)}%
                    </Typography>
                    <Slider
                      size="small"
                      min={0}
                      max={1}
                      step={0.05}
                      value={dslrState.nature_vivid_strength}
                      onChange={(_, v) => updateDslr({ nature_vivid_strength: v as number })}
                      data-testid="nature-vivid-strength-slider"
                    />
                  </Box>
                  <FormControlLabel
                    control={
                      <Switch
                        size="small"
                        checked={dslrState.protect_skin_tones}
                        onChange={(e) => updateDslr({ protect_skin_tones: e.target.checked })}
                        data-testid="nature-vivid-protect-skin-switch"
                      />
                    }
                    label={<Typography variant="caption">Detect &amp; Protect Skin Tones</Typography>}
                  />
                </Stack>
              )}
            </>
          )}
          {!dslrState.detail_enhance_enabled && !dslrState.nature_vivid_enabled && (
            <Stack direction="row" spacing={0.75} flexWrap="wrap" useFlexGap>
              <Chip
                size="small"
                label="Nature Vivid"
                clickable
                variant="outlined"
                data-testid="nature-vivid-chip"
                onClick={() => updateDslr({ nature_vivid_enabled: true })}
              />
            </Stack>
          )}
        </Stack>
      </Paper>

      {/* Optional Sky Replacement (Separate AI Feature — NOT part of DSLR Enhance) */}
      <Paper
        variant="outlined"
        data-testid="sky-replace-panel"
        sx={{
          p: 1.25,
          borderRadius: 2,
          borderColor: skyReplaceActive ? 'warning.main' : 'divider',
        }}
      >
        <Stack spacing={1}>
          <Stack direction="row" justifyContent="space-between" alignItems="center">
            <Button
              size="small"
              variant={skyReplaceActive ? 'contained' : 'outlined'}
              color="warning"
              data-testid="replace-sky-ai-btn"
              onClick={() => onToggleSkyReplace(!skyReplaceActive)}
            >
              Replace Sky (AI)
            </Button>
            <Typography variant="caption" color="text.secondary">
              Separate AI edit
            </Typography>
          </Stack>
          {skyReplaceActive && (
            <Stack spacing={1}>
              <FormControl size="small" fullWidth>
                <InputLabel>Sky Texture</InputLabel>
                <Select
                  label="Sky Texture"
                  value={skyReplaceState.sky_preset}
                  onChange={(e) =>
                    onChangeSkyReplaceState({
                      ...skyReplaceState,
                      sky_preset: e.target.value as SkyReplacePreset,
                    })
                  }
                  data-testid="sky-preset-select"
                >
                  <MenuItem value="clear_blue">Clear Blue</MenuItem>
                  <MenuItem value="sunset">Sunset</MenuItem>
                  <MenuItem value="dramatic_clouds">Dramatic Clouds</MenuItem>
                  <MenuItem value="custom">Upload Custom Sky</MenuItem>
                </Select>
              </FormControl>

              {skyReplaceState.sky_preset === 'custom' && (
                <Button size="small" variant="outlined" component="label">
                  Choose Sky Image
                  <input
                    type="file"
                    hidden
                    accept="image/*"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (!file) return;
                      const reader = new FileReader();
                      reader.onload = () => {
                        if (typeof reader.result === 'string') {
                          onChangeSkyReplaceState({ ...skyReplaceState, sky_image_b64: reader.result });
                        }
                      };
                      reader.readAsDataURL(file);
                    }}
                  />
                </Button>
              )}

              <Box>
                <Typography variant="caption" fontWeight={600}>
                  Sky Blend: {Math.round(skyReplaceState.blend_strength * 100)}%
                </Typography>
                <Slider
                  size="small"
                  min={0.1}
                  max={1}
                  step={0.05}
                  value={skyReplaceState.blend_strength}
                  onChange={(_, v) =>
                    onChangeSkyReplaceState({ ...skyReplaceState, blend_strength: v as number })
                  }
                />
              </Box>

              <FormControlLabel
                control={
                  <Checkbox
                    size="small"
                    checked={skyReplaceState.confirmed}
                    onChange={(e) =>
                      onChangeSkyReplaceState({ ...skyReplaceState, confirmed: e.target.checked })
                    }
                    data-testid="sky-replace-confirm-checkbox"
                  />
                }
                label={
                  <Typography variant="caption">
                    Confirm AI Sky Replacement (adds &quot;Sky replaced — not the original sky&quot;)
                  </Typography>
                }
              />
            </Stack>
          )}
        </Stack>
      </Paper>

      {/* One-Click Auto Enhance Chain */}
      <Paper
        variant="outlined"
        sx={{
          p: 1.25,
          borderRadius: 2,
          borderColor: autoEnhanceEnabled ? 'primary.main' : 'divider',
        }}
      >
        <Stack spacing={1}>
          <FormControlLabel
            control={
              <Switch
                size="small"
                checked={autoEnhanceEnabled}
                onChange={(e) => onToggleAutoEnhance(e.target.checked)}
                data-testid="auto-enhance-enable-switch"
              />
            }
            label={
              <Typography variant="caption" fontWeight={700} sx={{ display: 'flex', alignItems: 'center', gap: 0.5 }}>
                <AutoAwesomeOutlinedIcon fontSize="small" color="primary" />
                One-Click Auto Enhance Chain
              </Typography>
            }
          />
          {autoEnhanceEnabled && (
            <Stack spacing={0.5} sx={{ pl: 1 }}>
              <FormControl size="small" fullWidth sx={{ mb: 0.5 }}>
                <InputLabel>Source Quality</InputLabel>
                <Select
                  label="Source Quality"
                  value={autoEnhanceState.source_quality}
                  onChange={(e) => updateAe({ source_quality: e.target.value as AutoEnhanceSourceQuality })}
                  data-testid="ae-source-quality-select"
                >
                  <MenuItem value="auto">Auto-Detect Noise / Low Light</MenuItem>
                  <MenuItem value="clean">Clean (Phone / DSLR)</MenuItem>
                  <MenuItem value="low_light">Low light / Noisy (Webcam, Old Phone)</MenuItem>
                  <MenuItem value="very_noisy">Very noisy (Old Scan / Compressed)</MenuItem>
                </Select>
              </FormControl>
              <FormControlLabel
                control={<Checkbox size="small" checked={autoEnhanceState.enable_denoise} onChange={(e) => updateAe({ enable_denoise: e.target.checked })} />}
                label={<Typography variant="caption">1. Strong Denoise (Before Face HD &amp; Sharpen)</Typography>}
              />
              <FormControlLabel
                control={<Checkbox size="small" checked={autoEnhanceState.enable_face_restore} onChange={(e) => updateAe({ enable_face_restore: e.target.checked })} data-testid="ae-step-face" />}
                label={<Typography variant="caption">2. Face Restore (if faces detected)</Typography>}
              />
              <FormControlLabel
                control={<Checkbox size="small" checked={autoEnhanceState.enable_upscale} onChange={(e) => updateAe({ enable_upscale: e.target.checked })} data-testid="ae-step-upscale" />}
                label={<Typography variant="caption">3. Upscale 2×</Typography>}
              />
              <FormControlLabel
                control={<Checkbox size="small" checked={autoEnhanceState.enable_tone} onChange={(e) => updateAe({ enable_tone: e.target.checked })} />}
                label={<Typography variant="caption">4. Auto Tone &amp; Vibrance</Typography>}
              />
              <FormControlLabel
                control={<Checkbox size="small" checked={autoEnhanceState.enable_sharpen} onChange={(e) => updateAe({ enable_sharpen: e.target.checked })} />}
                label={<Typography variant="caption">5. Crisp Sharpen</Typography>}
              />
            </Stack>
          )}
        </Stack>
      </Paper>

      {estimate && (
        <Paper variant="outlined" sx={{ px: 1.25, py: 0.75, borderRadius: 2, bgcolor: 'action.hover' }}>
          <Typography variant="caption" color="text.secondary" data-testid="enhance-eta-text">
            Estimated time: ~{estimate.estimated_seconds}s on <strong>{estimate.device_label}</strong>
          </Typography>
        </Paper>
      )}

      {/* HD Upscale (Real-ESRGAN) */}
      <Paper variant="outlined" sx={{ p: 1.25, borderRadius: 2 }}>
        <Stack spacing={1.25}>
          <Typography variant="caption" fontWeight={700} sx={{ display: 'flex', alignItems: 'center', gap: 0.5 }}>
            <ZoomOutMapOutlinedIcon fontSize="small" color="primary" />
            HD Upscale (Real-ESRGAN)
          </Typography>
          <ToggleButtonGroup
            size="small"
            exclusive
            fullWidth
            value={value.upscale_scale}
            onChange={(_, v) => {
              if (v) update({ upscale_scale: v as 1 | 2 | 4 });
            }}
          >
            <ToggleButton value={1} data-testid="upscale-1x-btn" sx={{ minHeight: 40 }}>
              1× (Off)
            </ToggleButton>
            <ToggleButton value={2} data-testid="upscale-2x-btn" sx={{ minHeight: 40 }}>
              2× HD
            </ToggleButton>
            <ToggleButton value={4} data-testid="upscale-4x-btn" sx={{ minHeight: 40 }}>
              4× Ultra
            </ToggleButton>
          </ToggleButtonGroup>

          {value.upscale_scale > 1 && (
            <>
              <Stack direction="row" spacing={1}>
                <FormControl size="small" fullWidth>
                  <InputLabel>Tile Size</InputLabel>
                  <Select
                    label="Tile Size"
                    value={value.tile_size}
                    onChange={(e) => update({ tile_size: Number(e.target.value) })}
                  >
                    <MenuItem value={128}>128 px (Low VRAM)</MenuItem>
                    <MenuItem value={256}>256 px (Balanced)</MenuItem>
                    <MenuItem value={512}>512 px (Fast)</MenuItem>
                  </Select>
                </FormControl>
                <TextField
                  size="small"
                  type="number"
                  label="Max side (px)"
                  value={value.max_longest_side}
                  onChange={(e) => update({ max_longest_side: Math.max(256, Math.min(12000, Number(e.target.value) || 8000)) })}
                  inputProps={{ min: 256, max: 12000 }}
                  fullWidth
                />
              </Stack>
              <Box>
                <Typography variant="caption">
                  Film Grain Match (avoids plastic skin): {Math.round(value.grain_match * 100)}%
                </Typography>
                <Slider
                  size="small"
                  min={0}
                  max={1}
                  step={0.05}
                  value={value.grain_match}
                  onChange={(_, v) => update({ grain_match: v as number })}
                />
              </Box>
            </>
          )}
        </Stack>
      </Paper>

      {/* Denoise / Deblur / Low-Light / Dehaze */}
      <Paper variant="outlined" sx={{ p: 1.25, borderRadius: 2 }}>
        <Stack spacing={1}>
          <Typography variant="caption" fontWeight={700}>
            Detail &amp; Clarity
          </Typography>
          <Box>
            <Typography variant="caption">Denoise (NLMeans): {Math.round(value.denoise * 100)}%</Typography>
            <Slider
              size="small"
              min={0}
              max={1}
              step={0.05}
              value={value.denoise}
              onChange={(_, v) => update({ denoise: v as number })}
              data-testid="enhance-denoise-slider"
            />
          </Box>
          <Box>
            <Typography variant="caption">Deblur / Sharpen: {Math.round(value.deblur * 100)}%</Typography>
            <Slider
              size="small"
              min={0}
              max={1}
              step={0.05}
              value={value.deblur}
              onChange={(_, v) => update({ deblur: v as number })}
            />
          </Box>
          <Box>
            <Typography variant="caption">Low-Light Enhance: {Math.round(value.low_light * 100)}%</Typography>
            <Slider
              size="small"
              min={0}
              max={1}
              step={0.05}
              value={value.low_light}
              onChange={(_, v) => update({ low_light: v as number })}
            />
          </Box>
          <Box>
            <Typography variant="caption">Dehaze: {Math.round(value.dehaze * 100)}%</Typography>
            <Slider
              size="small"
              min={0}
              max={1}
              step={0.05}
              value={value.dehaze}
              onChange={(_, v) => update({ dehaze: v as number })}
            />
          </Box>
        </Stack>
      </Paper>

      {/* Color & Tone */}
      <Paper variant="outlined" sx={{ p: 1.25, borderRadius: 2 }}>
        <Stack spacing={1}>
          <FormControlLabel
            control={
              <Switch
                size="small"
                checked={value.auto_tone}
                onChange={(e) => update({ auto_tone: e.target.checked })}
                data-testid="enhance-auto-tone-switch"
              />
            }
            label={<Typography variant="caption" fontWeight={700}>Auto Color &amp; Tone (CLAHE)</Typography>}
          />
          <Box>
            <Typography variant="caption">White Balance (Cool ↔ Warm): {value.white_balance.toFixed(2)}</Typography>
            <Slider
              size="small"
              min={-1}
              max={1}
              step={0.05}
              value={value.white_balance}
              onChange={(_, v) => update({ white_balance: v as number })}
            />
          </Box>
          <Box>
            <Typography variant="caption">Exposure: {value.exposure.toFixed(2)}</Typography>
            <Slider
              size="small"
              min={-1}
              max={1}
              step={0.05}
              value={value.exposure}
              onChange={(_, v) => update({ exposure: v as number })}
            />
          </Box>
          <Box>
            <Typography variant="caption">Shadows: {value.shadows.toFixed(2)}</Typography>
            <Slider
              size="small"
              min={-1}
              max={1}
              step={0.05}
              value={value.shadows}
              onChange={(_, v) => update({ shadows: v as number })}
            />
          </Box>
          <Box>
            <Typography variant="caption">Highlights: {value.highlights.toFixed(2)}</Typography>
            <Slider
              size="small"
              min={-1}
              max={1}
              step={0.05}
              value={value.highlights}
              onChange={(_, v) => update({ highlights: v as number })}
            />
          </Box>
          <Box>
            <Typography variant="caption">Vibrance: {value.vibrance.toFixed(2)}</Typography>
            <Slider
              size="small"
              min={-1}
              max={1}
              step={0.05}
              value={value.vibrance}
              onChange={(_, v) => update({ vibrance: v as number })}
            />
          </Box>
        </Stack>
      </Paper>
    </Stack>
  );
}
