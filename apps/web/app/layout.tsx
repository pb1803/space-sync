import type { ReactNode } from "react";
import "./globals.css";
import "./capture.css";
export const metadata = { title: "Space Sync", description: "Design your space in 3D" };
export default function RootLayout({ children }: { children: ReactNode }) { return <html lang="en"><body>{children}</body></html>; }
