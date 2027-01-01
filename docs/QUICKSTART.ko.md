# SwiftFlow Dispersion 세분 격자 실행 안내

저장소의 최신 코드에서 JSON 한 개로 풍향 전환, 유량 변화, 차단을 함께 계산할 수 있습니다.
기본 격자의 절반 간격으로 누출원과 장애물 주변을 세분합니다.
예제는 기화된 수소를 지정한 가상 조건입니다.

## Windows PowerShell에서 실행

저장소 최상위 폴더에서 Python 3.11 이상을 사용합니다.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install ".[geometry,fast]"
.\.venv\Scripts\swiftflow-dispersion.exe demo.npz --case src/swiftflow_dispersion/demo_data/refined_vapor.json --profile
~~~

새 출력 파일명을 사용하세요. 요약 JSON의 농도 순서는 `thresholds_volpct`에서 확인합니다.
`distance_m`는 누출점에서 구름이 도달한 최대 수평 거리이고, `volume_m3`는
해당 기준 이상인 구름의 최대 체적입니다. 두 최대값의 발생 시각은 다를 수 있습니다.

## 결과 확인

~~~python
import numpy as np

with np.load("demo.npz", allow_pickle=False) as fields:
    print(fields["thresholds_volpct"])
    print(fields["snapshot_horizontal_distances_m"].max(axis=0))
    print(fields["snapshot_volumes_m3"].max(axis=0))
    print(fields["snapshot_boundary_contact"].any(axis=(0, 2)))
~~~

외곽 경계에 닿은 구름은 계산 영역 밖으로 더 이어질 수 있습니다.
해소 시각이 비어 있으면 최초 도달 여부와 종료 시점의 초과 여부를 함께 확인하세요.
농도 판정에는 출력 시점의 순간값을 사용하며, 저장한 3D 농도장은 구간 평균 상태에서 계산합니다.

## 병렬 실행과 반복 사례

JSON 최상위에 `"compile_flux": true`와 `"parallel_flux": true`를 추가하고
PowerShell에서 `$env:NUMBA_NUM_THREADS = "5"`를 설정한 뒤 새 파일명으로 실행합니다.
여러 누출 조건의 형상과 풍장이 같다면 배치에서 `--workers 1`로 순차 실행하면
준비된 형상과 풍장을 재사용할 수 있습니다. 여러 작업자를 쓰면 작업자마다 별도로 준비합니다.

[입력·출력 및 Python API](REFINED_TRANSPORT.md) · [Box056 계산 비교](BOX056_RESULTS.md) · [검증 범위](VALIDATION.md)
