# 메시지 인증 코드(MAC)와 전자서명·토큰 검증

## 1. 개요: 무결성과 인증의 두 축
암호화(Encryption)는 **기밀성(Confidentiality)**을 보장할 뿐, 데이터의 변조 여부나 송신자 신원은 증명하지 못합니다. 이를 해결하기 위해 **대칭키 기반의 MAC**과 **비대칭키 기반의 전자서명**을 사용합니다.

| 구분 | MAC (Message Authentication Code) | 전자서명 (Digital Signature) |
| :--- | :--- | :--- |
| **사용 키** | 송신자·수신자가 동일한 **비밀키(Shared Secret)** 공유 | 송신자 **개인키(Private Key)** 서명, 누구나 **공개키(Public Key)** 검증 |
| **부인 방지(Non-Repudiation)** | 불가 (양쪽 모두 같은 키를 가지므로 제3자 입증 불가) | **가능** (오직 개인키 소유자만 서명 생성 가능) |
| **연산 속도** | 매우 빠름 (해시 또는 블록 암호 기반) | 상대적으로 느림 (타원곡선·격자 등 공개키 연산) |
| **대표 알고리즘** | HMAC-SHA256, AES-CMAC, Poly1305 | Ed25519(EdDSA), ECDSA(P-256), ML-DSA(PQC) |

---

## 2. 주요 MAC 구조 및 실전 보안 포인트

### ① HMAC (Hash-based MAC)
* **원리:** 비밀키($K$)와 메시지($M$)를 안쪽(inner)·바깥쪽(outer) 패딩과 결합해 해시 함수를 2회 적용합니다.
  $$\text{HMAC}(K, M) = H\big((K' \oplus \text{opad}) \parallel H((K' \oplus \text{ipad}) \parallel M)\big)$$
* **특징:** 단순 해시 결합($H(K \parallel M)$)에서 발생하는 **길이 확장 공격(Length Extension Attack)**을 구조적으로 차단합니다.

### ② CMAC / Poly1305
* **AES-CMAC:** 블록 암호(AES)의 CBC 모드를 변형해 고정 길이 인증 태그를 생성하며, 하드웨어 가속(AES-NI) 환경이나 IoT·임베디드 통신에서 주로 쓰입니다.
* **Poly1305:** 일회용 키와 다항식 평가를 이용해 초고속으로 인증 태그를 생성하며, 주로 `ChaCha20-Poly1305` AEAD 구성에 결합됩니다.

### ③ 실전 검증 주의사항 (Timing Attack 방어)
* 수신 측에서 계산한 MAC 값과 전달받은 태그를 비교할 때 일반 문자열 비교(`==`)를 쓰면 첫 불일치 바이트에서 즉시 반환되어 시간차가 발생합니다.
* 반드시 **상수 시간 비교(Constant-Time Comparison, 예: `hmac.compare_digest`)**를 사용해야 합니다.

---

## 3. 현대 전자서명 알고리즘 비교

| 알고리즘 | 기반 수학 문제 | 핵심 특징 및 R&D 포인트 |
| :--- | :--- | :--- |
| **ECDSA** | 타원곡선 이산로그(ECDLP) | TLS, 블록체인, JWT(`ES256`) 표준. 서명 시 매번 **완전히 무작위이고 유일한 난수($k$)**가 필수(난수 재사용 시 개인키 즉시 노출). |
| **EdDSA (Ed25519)** | 뒤틀린 에드워즈 곡선 | 난수 생성기 의존 없이 메시지·개인키에서 결정론적으로 $k$를 도출해 구현 실수 원천 차단. 서명·검증 속도가 빠르고 부채널 내성이 우수. |
| **ML-DSA (Dilithium)** | 격자(Module-LWE) | NIST 표준 양자내성 전자서명. 기존 ECC 대비 서명·공개키 크기가 수 KB 단위로 커져 네트워크 패킷 분할 고려 필요. |

---

## 4. 실전 응용: JWT(JWS) 무결성 검증 구조
웹·API 인증에 널리 쓰이는 JWT(JSON Web Token)는 **Header.Payload.Signature** 구조를 가지며, 암호화가 아닌 **무결성·인증(JWS)**이 핵심입니다.

1. **서명 대상:** `Base64Url(Header) + "." + Base64Url(Payload)`
2. **서명 방식 선택:**
   * **단일 서버·내부 마이크로서비스:** `HS256` (HMAC-SHA256) — 대칭키 공유가 안전할 때 유리.
   * **외부 IdP·분산 환경(OAuth 2.0 / OIDC):** `RS256` 또는 `ES256` / `EdDSA` — 인증 서버만 개인키를 보관하고, 각 서비스는 공개키(JWKS)로 독립 검증.
3. **핵심 방어 수칙:** 토큰 헤더의 `alg` 필드를 신뢰하지 말고 서버 설정에 허용된 알고리즘 화이트리스트를 강제해 `alg: none` 우회나 키 혼동(Key Confusion) 공격을 차단해야 합니다.
