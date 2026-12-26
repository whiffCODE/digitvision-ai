export interface HealthResponse {
  status: "ok";
  version: string;
}

export type ConnectionStatus =
  | "checking"
  | "connected"
  | "disconnected";