// This file centralizes configuration variables for the application.
// The server URL is loaded from an environment variable, with a fallback for local development.
export const LABELING_SERVER_URL = (import.meta as any).env?.VITE_LABELING_SERVER_URL || "http://api_server_url:8000";