import type { DemoPresetScene } from "../../data/demoFixtures";

interface IllustrativePortraitSceneProps {
  scene: DemoPresetScene;
}

/**
 * Self-contained 960x540 (16:9) illustrative SVG scene so prototype mode
 * works offline without external image rights issues, always labeled "Ảnh minh họa".
 */
export function IllustrativePortraitScene({
  scene,
}: IllustrativePortraitSceneProps) {
  const isLowLight = scene === "uncertain_low_light";
  const isMulti = scene === "multi_face";
  const isEmpty = scene === "no_face";

  return (
    <div className="relative h-full w-full select-none bg-[#09111F]">
      <svg
        viewBox="0 0 960 540"
        preserveAspectRatio="xMidYMid meet"
        className="h-full w-full"
        role="img"
        aria-label="Khung hình chân dung minh họa cho chế độ prototype"
      >
        <defs>
          <radialGradient id="labLight" cx="50%" cy="38%" r="60%">
            <stop
              offset="0%"
              stopColor={isLowLight ? "#1D2A3F" : "#273A57"}
              stopOpacity="1"
            />
            <stop offset="100%" stopColor="#080E1A" stopOpacity="1" />
          </radialGradient>
          <linearGradient id="shadowMask" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#030712" stopOpacity="0.72" />
            <stop offset="55%" stopColor="#030712" stopOpacity="0.25" />
            <stop offset="100%" stopColor="#030712" stopOpacity="0" />
          </linearGradient>
        </defs>

        <rect width="960" height="540" fill="url(#labLight)" />

        {/* Subtle lab reference grid */}
        <g stroke="#1E2D45" strokeWidth="1" opacity="0.45">
          <line x1="0" y1="135" x2="960" y2="135" />
          <line x1="0" y1="270" x2="960" y2="270" />
          <line x1="0" y1="405" x2="960" y2="405" />
          <line x1="240" y1="0" x2="240" y2="540" />
          <line x1="480" y1="0" x2="480" y2="540" />
          <line x1="720" y1="0" x2="720" y2="540" />
        </g>

        {isEmpty && (
          <g fill="#64748B" textAnchor="middle">
            <rect
              x="360"
              y="185"
              width="240"
              height="150"
              rx="14"
              fill="#0F1B2E"
              stroke="#253349"
              strokeDasharray="6 6"
            />
            <text x="480" y="255" fontSize="16" fontWeight="600" fill="#94A3B8">
              Khung cảnh trống (không có người)
            </text>
            <text x="480" y="282" fontSize="13" fill="#64748B">
              MediaPipe không trả về vùng khuôn mặt
            </text>
          </g>
        )}

        {!isEmpty && !isMulti && (
          <g opacity={isLowLight ? 0.58 : 0.96}>
            {/* Shoulders */}
            <path
              d="M310 540 C325 435, 395 405, 480 405 C565 405, 635 435, 650 540 Z"
              fill="#1E2F49"
            />
            {/* Neck */}
            <rect x="444" y="345" width="72" height="75" rx="22" fill="#C99E82" />
            {/* Head */}
            <ellipse cx="480" cy="255" rx="108" ry="132" fill="#D9AE91" />
            {/* Hair */}
            <path
              d="M372 242 C372 140, 425 110, 480 110 C535 110, 588 140, 588 242 C572 192, 540 168, 480 168 C420 168, 388 192, 372 242 Z"
              fill="#1E293B"
            />
            {/* Eyes */}
            <ellipse cx="436" cy="246" rx="13" ry="8" fill="#0F172A" />
            <ellipse cx="524" cy="246" rx="13" ry="8" fill="#0F172A" />
            <circle cx="440" cy="244" r="3" fill="#F8FAFC" />
            <circle cx="528" cy="244" r="3" fill="#F8FAFC" />
            {/* Eyebrows */}
            <path d="M416 226 Q436 218 456 225" stroke="#1E293B" strokeWidth="5" fill="none" strokeLinecap="round" />
            <path d="M504 225 Q524 218 544 226" stroke="#1E293B" strokeWidth="5" fill="none" strokeLinecap="round" />
            {/* Nose */}
            <path d="M480 248 L474 288 L488 292" stroke="#B08164" strokeWidth="4" fill="none" strokeLinecap="round" strokeLinejoin="round" />
            {/* Mouth */}
            {isLowLight ? (
              <path d="M448 328 Q480 324 512 328" stroke="#7C4A3A" strokeWidth="5" fill="none" strokeLinecap="round" />
            ) : (
              <path d="M440 318 Q480 352 520 318" stroke="#7C4A3A" strokeWidth="6" fill="none" strokeLinecap="round" />
            )}
          </g>
        )}

        {isMulti && (
          <g>
            {/* Person 1 (left, Happy) */}
            <path d="M160 540 C172 440, 232 415, 295 415 C358 415, 418 440, 430 540 Z" fill="#1E2F49" />
            <rect x="266" y="340" width="58" height="82" rx="18" fill="#C99E82" />
            <ellipse cx="295" cy="252" rx="92" ry="114" fill="#D9AE91" />
            <path d="M203 238 C203 150, 248 125, 295 125 C342 125, 387 150, 387 238 C372 195, 344 176, 295 176 C246 176, 218 195, 203 238 Z" fill="#1E293B" />
            <circle cx="258" cy="244" r="7" fill="#0F172A" />
            <circle cx="332" cy="244" r="7" fill="#0F172A" />
            <path d="M262 308 Q295 336 328 308" stroke="#7C4A3A" strokeWidth="5" fill="none" strokeLinecap="round" />

            {/* Person 2 (right, Surprise) */}
            <path d="M510 540 C524 445, 584 420, 648 420 C712 420, 772 445, 786 540 Z" fill="#233754" />
            <rect x="619" y="348" width="58" height="80" rx="18" fill="#C19377" />
            <ellipse cx="648" cy="264" rx="90" ry="112" fill="#D2A487" />
            <path d="M558 250 C558 164, 602 140, 648 140 C694 140, 738 164, 738 250 C724 206, 696 188, 648 188 C600 188, 572 206, 558 250 Z" fill="#0F172A" />
            <circle cx="612" cy="254" r="7" fill="#0F172A" />
            <circle cx="684" cy="254" r="7" fill="#0F172A" />
            <ellipse cx="648" cy="322" rx="14" ry="16" fill="#7C4A3A" />
          </g>
        )}

        {isLowLight && <rect width="960" height="540" fill="url(#shadowMask)" />}
      </svg>

      {/* Required label inside frame */}
      <div className="pointer-events-none absolute left-3 top-3 rounded-md border border-[#F59E0B]/50 bg-[#0B1220]/85 px-2.5 py-1 text-xs font-medium text-[#F59E0B]">
        Ảnh minh họa
      </div>
    </div>
  );
}
