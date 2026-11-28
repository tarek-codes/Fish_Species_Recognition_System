export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export interface ModelEntry {
  id: string;
  name: string;
  short_name: string;
  family: string;
  stage: string;
  badge: string;
  is_default: boolean;
  val_macro_f1: number | null;
  test_macro_f1: number | null;
  ood_top1_acc: number | null;
  params_m: number;
  size_mb: number;
  threshold: number;
  description: string;
  loaded?: boolean;
}

export interface PredictionItem {
  rank: number;
  species: string;
  english: string;
  bangla: string;
  scientific: string;
  confidence: number;
  confidence_pct: number;
}

export interface SinglePredictResult {
  filename?: string;
  image_dimensions?: { width: number; height: number };
  model_id: string;
  model_name: string;
  short_name: string;
  family: string;
  badge: string;
  is_default: boolean;
  val_macro_f1: number | null;
  ood_top1_acc: number | null;
  params_m: number;
  top_prediction: PredictionItem;
  top_k: PredictionItem[];
  is_uncertain: boolean;
  confidence_threshold: number;
  latency_ms: number;
  device: string;
  agrees_with_consensus?: boolean;
}

export interface CompareAllResponse {
  filename: string;
  image_dimensions: { width: number; height: number };
  models_compared: number;
  total_latency_ms: number;
  consensus: {
    species: string;
    english: string;
    bangla: string;
    scientific: string;
    votes: number;
    total_models: number;
    agreement_pct: number;
    avg_confidence_pct: number;
    vote_breakdown: Record<string, number>;
  };
  results: SinglePredictResult[];
}

export interface SampleImage {
  id: string;
  species: string;
  english: string;
  bangla: string;
  filename: string;
}

export interface SpeciesItem {
  id: string;
  english: string;
  bangla: string;
  scientific: string;
}

export interface UploadedItem {
  id: string;
  file: File;
  previewUrl: string;
  width?: number;
  height?: number;
}

export interface HealthInfo {
  status: string;
  device: string;
  default_model_id: string;
  default_model_name: string;
  available_models_count: number;
  loaded_models_count: number;
  num_classes: number;
  final_test_macro_f1: number;
  onnx_size_mb: number;
}

export interface MetricsResponse {
  health: HealthInfo;
  model_comparison?: Array<{
    run_name: string;
    stage: string;
    best_val_macro_f1: number;
    val_accuracy: number;
    val_lowest_class_f1: number;
    gpu_latency_ms: number;
    total_params: number;
  }>;
  ood_evaluation?: {
    dataset_name: string;
    total_images: number;
    top1_accuracy: number;
    top3_accuracy: number;
    macro_f1: number;
    per_class: Array<{
      ood_class: string;
      mapped_class: string;
      n: number;
      correct: number;
      accuracy: number;
      mean_conf_pct: number;
    }>;
  };
}

export interface ExplainFeatureMap {
  rank: number;
  channel_idx: number;
  importance_pct: number;
  grad_weight: number;
  mean_activation: number;
  max_activation: number;
  image_b64: string;
}

export interface ExplainHeadDim {
  dim_idx: number;
  activation: number;
  class_weight: number;
  logit_contribution: number;
}

export interface ExplainResponse {
  filename?: string;
  image_dimensions?: { width: number; height: number };
  model_id: string;
  model_name: string;
  short_name: string;
  explain_note?: string | null;
  target_layer: string;
  target_class: {
    class_idx: number;
    species: string;
    english: string;
    bangla: string;
    scientific: string;
    confidence_pct: number;
  };
  top_k: Array<{
    rank: number;
    class_idx: number;
    species: string;
    english: string;
    bangla: string;
    scientific: string;
    confidence_pct: number;
  }>;
  gradcam: {
    input_b64: string;
    overlay_b64: string;
    heatmap_b64: string;
    spatial_grid: string;
    peak_intensity: number;
  };
  feature_maps: ExplainFeatureMap[];
  embedding: {
    backbone_dim: number;
    head_dim: number;
    l2_norm: number;
    mean: number;
    std: number;
    sparsity_pct: number;
    sparkline: number[];
    top_contributing_dims: ExplainHeadDim[];
  };
  latency_ms: number;
}
