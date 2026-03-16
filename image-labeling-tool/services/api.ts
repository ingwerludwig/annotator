
import type { ImageAnnotation, BoundingBox, ApiImagePayload } from '../types';
import { generateMockBatch, storeAnnotationsInMockDb, retrieveAnnotationsFromMockDb } from './mock-server';
import { LABELING_SERVER_URL } from '../config';

const transformPayloadToAnnotation = (payload: ApiImagePayload): ImageAnnotation => {
  // Use labeler_bbox if present, otherwise fall back to model predictions (default_bbox).
  // This applies even when the labeler previously cleared the image — predictions serve
  // as re-annotation suggestions that the user can accept, modify, or clear again.
  const sourceBoxes = payload.labeler_bbox.length > 0
    ? payload.labeler_bbox
    : payload.default_bbox;

  const boxes: BoundingBox[] = sourceBoxes.map(([classId, x1, y1, x2 ,y2], index) => ({
      id: Date.now() + index, // Generate a unique enough ID for the session
      label: payload.classes[classId] || 'unknown', // Look up class name from the classes object
      x1,
      y1,
      x2,
      y2,
  }));

  return {
      id: payload.image_id,
      url: payload.image_url.startsWith('http') ? payload.image_url : LABELING_SERVER_URL + payload.image_url,
      boxes: boxes,
      naturalWidth: payload.image_width,
      naturalHeight: payload.image_height,
      hadLabelerAnnotation: payload.labeler_bbox.length > 0,
  };
};


export const fetchImageBatch = async (batchSize: number, labelerName: string): Promise<{ annotations: ImageAnnotation[], labels: string[], totalLabeledCount: number }> => {
  try {
    const response = await fetch(LABELING_SERVER_URL + '/get_batch/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        batch_size: batchSize,
        labeler_name: labelerName,
      }),
    });

    if (!response.ok) {
      throw new Error(`API error: ${response.status} ${response.statusText}`);
    }

    // The backend is expected to return a structure like:
    // { payloads: ApiImagePayload[], total_labeled_count: number }
    const data = await response.json();
    
    const apiPayloads: ApiImagePayload[] = data.payloads;
    const allLabels = apiPayloads.flatMap(p => Object.values(p.classes));
    const uniqueLabels = [...new Set(allLabels)].sort();
    const annotations = apiPayloads.map(transformPayloadToAnnotation);
    const totalLabeledCount = data.total_labeled_count;

    console.log('Fetched and transformed batch from real API:', { annotations, labels: uniqueLabels, totalLabeledCount });
    return { annotations, labels: uniqueLabels, totalLabeledCount };

  } catch (error) {
    console.error("Failed to fetch image batch from API:", error);
    throw error; // Propagate the error to be handled by the UI
  }
};

export const saveAnnotations = async (data: { labelerName: string; annotations: ImageAnnotation[] }): Promise<{ success: boolean }> => {
    // CRITICAL: Convert relative coordinates back to absolute pixel coordinates before saving.
    const annotationsToSave = data.annotations.map(anno => {
      if (!anno.naturalWidth || !anno.naturalHeight) {
        console.warn(`Cannot convert coordinates for image ${anno.id} due to missing dimensions.`);
        return anno; // Save as-is if dimensions are missing
      }

      const convertedBoxes = anno.boxes.map(box => ({
        ...box,
        x1: Math.round(box.x1 * anno.naturalWidth!),
        y1: Math.round(box.y1 * anno.naturalHeight!),
        x2: Math.round(box.x2 * anno.naturalWidth!),
        y2: Math.round(box.y2 * anno.naturalHeight!),
      }));

      return { ...anno, boxes: convertedBoxes };
    });
  
    try {
      const response = await fetch(LABELING_SERVER_URL + '/save_annotations/', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          labeler_name: data.labelerName,
          annotations: annotationsToSave, // Send the converted data
        }),
      });

      if (!response.ok) {
        throw new Error(`API error: ${response.status} ${response.statusText}`);
      }

      const result = await response.json(); // e.g., { success: true }
      console.log('Annotations saved successfully via API.');
      return result;

    } catch (error) {
      console.error('Failed to save annotations via API:', error);
      return { success: false };
    }
    
};

export const downloadAnnotations = async (data: { labelerName: string }): Promise<{ success: boolean }> => {
  // TODO
};

export const fetchImage = async (imageId: string, labelerName: string): Promise<ImageAnnotation | null> => {
  try {
    const response = await fetch(LABELING_SERVER_URL + '/get_image/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image_id: imageId, labeler_name: labelerName }),
    });
    if (!response.ok) return null;
    const payload: ApiImagePayload = await response.json();
    return transformPayloadToAnnotation(payload);
  } catch {
    return null;
  }
};

export const fetchLabeledBatch = async (batchSize: number, labelerName: string, offset: number): Promise<{ annotations: ImageAnnotation[], labels: string[], totalLabeledCount: number }> => {
  try {
    const response = await fetch(LABELING_SERVER_URL + '/get_labeled_batch/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        batch_size: batchSize,
        labeler_name: labelerName,
        offset: offset,
      }),
    });

    if (!response.ok) {
      throw new Error(`API error: ${response.status} ${response.statusText}`);
    }

    const data = await response.json();
    const apiPayloads: ApiImagePayload[] = data.payloads;
    const allLabels = apiPayloads.flatMap(p => Object.values(p.classes));
    const uniqueLabels = [...new Set(allLabels)].sort();
    const annotations = apiPayloads.map(transformPayloadToAnnotation);
    const totalLabeledCount = data.total_labeled_count;

    return { annotations, labels: uniqueLabels, totalLabeledCount };
  } catch (error) {
    console.error("Failed to fetch labeled batch from API:", error);
    throw error;
  }
};

export const triggerTraining = async (data: { labelerName: string }): Promise<{ success: boolean; message: string }> => {
  try {
    const response = await fetch(LABELING_SERVER_URL + '/trigger_training/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        labeler_name: data.labelerName,
      }),
    });

    const result = await response.json();
    return result;
  } catch (error) {
    console.error('Failed to trigger training:', error);
    return { success: false, message: 'Failed to connect to server.' };
  }
};

export const getTrainingStatus = async (): Promise<{ status: string; message: string }> => {
  try {
    const response = await fetch(LABELING_SERVER_URL + '/training_status/');
    return await response.json();
  } catch (error) {
    console.error('Failed to get training status:', error);
    return { status: 'unknown', message: 'Failed to connect to server.' };
  }
};

export const triggerInference = async (data: { labelerName: string; predictIds?: string[] }): Promise<{ success: boolean; message: string }> => {
  try {
    const response = await fetch(LABELING_SERVER_URL + '/trigger_inference/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        labeler_name: data.labelerName,
        predict_ids: data.predictIds ?? [],
      }),
    });
    const result = await response.json();
    return result;
  } catch (error) {
    console.error('Failed to trigger inference:', error);
    return { success: false, message: 'Failed to connect to server.' };
  }
};

export const getInferenceStatus = async (): Promise<{ status: string; message: string; can_undo: boolean; can_redo: boolean }> => {
  try {
    const response = await fetch(LABELING_SERVER_URL + '/inference_status/');
    return await response.json();
  } catch (error) {
    return { status: 'unknown', message: 'Failed to connect to server.', can_undo: false, can_redo: false };
  }
};

export const peekNextBatch = async (data: { labelerName: string; batchSize: number }): Promise<{ image_ids: string[] }> => {
  try {
    const response = await fetch(LABELING_SERVER_URL + '/peek_batch/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ labeler_name: data.labelerName, batch_size: data.batchSize }),
    });
    return await response.json();
  } catch (error) {
    return { image_ids: [] };
  }
};

export const undoPredictions = async (): Promise<{ success: boolean; message: string; deleted_ids?: string[]; can_undo: boolean; can_redo: boolean }> => {
  try {
    const response = await fetch(LABELING_SERVER_URL + '/undo_predictions/', { method: 'POST' });
    return await response.json();
  } catch (error) {
    return { success: false, message: 'Failed to connect to server.', can_undo: false, can_redo: false };
  }
};

export const redoPredictions = async (): Promise<{ success: boolean; message: string; restored_ids?: string[]; can_undo: boolean; can_redo: boolean }> => {
  try {
    const response = await fetch(LABELING_SERVER_URL + '/redo_predictions/', { method: 'POST' });
    return await response.json();
  } catch (error) {
    return { success: false, message: 'Failed to connect to server.', can_undo: false, can_redo: false };
  }
};

export const exportCOCO = async (data: { labelerName: string }): Promise<{ success: boolean; message: string; output_path: string }> => {
  try {
    const response = await fetch(LABELING_SERVER_URL + '/export_coco/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ labeler_name: data.labelerName }),
    });
    return await response.json();
  } catch (error) {
    console.error('Failed to export COCO:', error);
    return { success: false, message: 'Failed to connect to server.', output_path: '' };
  }
};

export const fetchAllImagesStatus = async (labelerName: string): Promise<{ images: { id: string; annotated: boolean }[]; total: number }> => {
  try {
    const response = await fetch(`${LABELING_SERVER_URL}/images_status/?labeler_name=${encodeURIComponent(labelerName)}`);
    return await response.json();
  } catch (error) {
    console.error('Failed to fetch images status:', error);
    return { images: [], total: 0 };
  }
};

export const fetchBatchAtOffset = async (labelerName: string, batchSize: number, offset: number): Promise<{ annotations: ImageAnnotation[]; labels: string[]; totalLabeledCount: number }> => {
  try {
    const response = await fetch(LABELING_SERVER_URL + '/get_batch_at_offset/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ labeler_name: labelerName, batch_size: batchSize, offset }),
    });
    const data = await response.json();
    const apiPayloads: ApiImagePayload[] = data.payloads;
    const allLabels = apiPayloads.flatMap(p => Object.values(p.classes));
    const uniqueLabels = [...new Set(allLabels)].sort();
    const annotations = apiPayloads.map(transformPayloadToAnnotation);
    return { annotations, labels: uniqueLabels, totalLabeledCount: data.total_labeled_count };
  } catch (error) {
    console.error('Failed to fetch batch at offset:', error);
    throw error;
  }
};
