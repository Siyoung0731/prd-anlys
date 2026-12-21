import time

from django.core.management.base import BaseCommand

from analytics import monitor


class Command(BaseCommand):
    help = "A/B/C 라인의 모니터링용 측정값을 주기적으로 생성합니다 (Ctrl+C로 종료)."

    def add_arguments(self, parser):
        parser.add_argument("--interval", type=float, default=3.0)

    def handle(self, *args, **opts):
        self.stdout.write(f"시뮬레이터 시작 (간격 {opts['interval']}초)")
        try:
            while True:
                monitor.simulate_tick()
                time.sleep(opts["interval"])
        except KeyboardInterrupt:
            self.stdout.write("종료")
